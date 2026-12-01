#!/usr/bin/env python3
"""
Système de test (backtest) Forex : suivi de tendance diversifié, ciblage de
volatilité, frais réalistes, validation walk-forward, Deflated Sharpe Ratio
et méta-labeling par machine learning.

Sources de données :
  --source ecb        cours de référence journaliers BCE (internet requis)
  --source csv        fichier CSV : 1re colonne = date, autres colonnes = paires
  --source synthetic  marchés simulés avec de faibles tendances (validation du code)
  --source random     marches simulés SANS tendance (contrôle anti-illusion :
                      le système doit y montrer un résultat nul ou négatif)

Exemples :
  python backtest.py --source ecb --start 2000-01-01
  python backtest.py --source csv --csv mes_cours.csv
  python backtest.py --source random

Avertissement : outil d'étude. Un résultat de backtest ne garantit aucun
résultat futur.
"""
from __future__ import annotations

import argparse
import io
import math
import os
import sys
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

TRADING_DAYS = 252

ECB_CCYS = ["USD", "JPY", "GBP", "CHF", "AUD", "CAD", "NZD", "SEK", "NOK"]

DEFAULT_PAIRS = [
    "EUR/USD", "EUR/JPY", "EUR/GBP", "EUR/CHF", "EUR/AUD", "EUR/CAD",
    "EUR/SEK", "EUR/NOK", "GBP/USD", "USD/JPY", "USD/CHF", "AUD/USD",
    "USD/CAD", "NZD/USD",
]

MAJORS = {"EUR/USD", "USD/JPY", "GBP/USD", "USD/CHF", "AUD/USD", "USD/CAD",
          "EUR/GBP", "EUR/JPY", "EUR/CHF", "NZD/USD"}


def default_cost_bps(pair: str) -> float:
    """Coût par unité de notionnel échangée, aller simple, en points de base.
    Inclut spread, commission et glissement. Volontairement prudent :
    EUR/USD ≈ 1 pip aller-retour ≈ 0,9 pb, ici 1,0 pb aller simple."""
    if pair in MAJORS:
        return 1.0
    if any(c in pair for c in ("SEK", "NOK")):
        return 3.0
    return 1.5


# --------------------------------------------------------------------------
# Données
# --------------------------------------------------------------------------

def eur_rates_to_pairs(wide: pd.DataFrame, pairs: list[str]) -> pd.DataFrame:
    """`wide` : unités de devise pour 1 EUR (format BCE). Construit les paires."""
    wide = wide.copy()
    wide["EUR"] = 1.0
    out = {}
    for p in pairs:
        base, quote = p.split("/")
        if base not in wide or quote not in wide:
            continue
        out[p] = wide[quote] / wide[base]
    prices = pd.DataFrame(out).sort_index()
    prices = prices.asfreq("B").ffill().dropna(how="any")
    return prices


def load_ecb(start: str, pairs: list[str]) -> pd.DataFrame:
    import urllib.request
    key = "+".join(ECB_CCYS)
    url = ("https://data-api.ecb.europa.eu/service/data/EXR/"
           f"D.{key}.EUR.SP00.A?format=csvdata&startPeriod={start}")
    print(f"Téléchargement BCE : {url}")
    with urllib.request.urlopen(url, timeout=120) as r:
        raw = r.read().decode("utf-8")
    df = pd.read_csv(io.StringIO(raw))
    wide = df.pivot(index="TIME_PERIOD", columns="CURRENCY", values="OBS_VALUE")
    wide.index = pd.to_datetime(wide.index)
    return eur_rates_to_pairs(wide.astype(float), pairs)


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index().astype(float)
    return df.asfreq("B").ffill().dropna(how="any")


def synthetic_prices(pairs: list[str], n_days: int = 6500,
                     trend_strength: float = 1.0, seed: int = 7,
                     start: str = "2000-01-03") -> pd.DataFrame:
    """Simule des cours contre EUR : facteur commun + bruit à queues épaisses
    (Student t, 5 ddl) + dérive persistante (régimes de tendance).
    trend_strength = 0 -> marche aléatoire pure, aucun avantage exploitable."""
    rng = np.random.default_rng(seed)
    k = len(ECB_CCYS)
    vol = rng.uniform(0.0045, 0.0075, k)          # 7 % à 12 % annualisé
    load = rng.uniform(0.3, 0.7, k)
    dof = 5

    def tdraw(size):
        return rng.standard_t(dof, size) / math.sqrt(dof / (dof - 2))

    f = tdraw(n_days)
    e = tdraw((n_days, k))
    shocks = (load * f[:, None] + np.sqrt(1 - load ** 2) * e) * vol

    phi = 0.996
    drift_sd = trend_strength * 0.035 * vol * math.sqrt(1 - phi ** 2)
    mu = np.zeros((n_days, k))
    for t in range(1, n_days):
        mu[t] = phi * mu[t - 1] + drift_sd * rng.standard_normal(k)

    levels = np.array([1.10, 130.0, 0.85, 1.10, 1.60, 1.45, 1.75, 10.0, 10.0])
    logr = np.cumsum(mu + shocks, axis=0)
    idx = pd.bdate_range(start, periods=n_days)
    wide = pd.DataFrame(levels * np.exp(logr), index=idx, columns=ECB_CCYS)
    return eur_rates_to_pairs(wide, pairs)


# --------------------------------------------------------------------------
# Stratégie
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Params:
    lookbacks: tuple = (20, 60, 120, 250)   # horizons de tendance (jours)
    vol_span: int = 60                      # fenêtre EWMA de volatilité
    target_vol: float = 0.10                # volatilité annuelle visée du portefeuille
    max_gross: float = 4.0                  # levier brut maximum (somme |notionnels| / capital)
    buffer: float = 0.2                     # bande de non-transaction (fraction d'une position pleine)
    financing_bps_year: float = 50.0        # coût de financement / swap sur le notionnel brut
    cost_mult: float = 1.0                  # multiplicateur des frais (test de sensibilité)

    def label(self) -> str:
        lb = "-".join(str(x) for x in self.lookbacks)
        return f"LB[{lb}] buf{self.buffer:.1f}"


def trend_signal(logp: pd.DataFrame, lookbacks) -> pd.DataFrame:
    """Moyenne des signes des rendements passés sur plusieurs horizons, dans [-1, 1]."""
    sigs = [np.sign(logp - logp.shift(n)) for n in lookbacks]
    return sum(sigs) / len(sigs)


def run_backtest(prices: pd.DataFrame, p: Params,
                 size_mult: pd.DataFrame | None = None,
                 costs_bps: dict | None = None) -> dict:
    """Position décidée à la clôture t, appliquée au rendement t+1 (pas de regard vers le futur)."""
    logp = np.log(prices)
    lr = logp.diff()
    r = prices.pct_change()
    n = prices.shape[1]

    vol = lr.ewm(span=p.vol_span, min_periods=p.vol_span).std() * math.sqrt(TRADING_DAYS)
    sig = trend_signal(logp, p.lookbacks)
    if size_mult is not None:
        sig = sig * size_mult.reindex_like(sig).fillna(1.0)

    per_asset = p.target_vol / math.sqrt(n)
    raw = sig * per_asset / vol

    raw_port = (raw.shift(1) * r).sum(axis=1, min_count=1)
    port_vol = raw_port.ewm(span=120, min_periods=120).std() * math.sqrt(TRADING_DAYS)
    scale = (p.target_vol / port_vol).clip(upper=10.0)

    target = raw.mul(scale, axis=0)
    gross = target.abs().sum(axis=1)
    cap = (p.max_gross / gross).clip(upper=1.0).fillna(1.0)
    target = target.mul(cap, axis=0)
    full = (per_asset / vol).mul(scale, axis=0).mul(cap, axis=0)

    T = np.nan_to_num(target.to_numpy())
    F = np.nan_to_num(full.to_numpy())
    held = np.zeros_like(T)
    cur = np.zeros(n)
    for i in range(len(T)):
        trade = np.abs(T[i] - cur) > p.buffer * F[i]
        cur = np.where(trade, T[i], cur)
        held[i] = cur
    pos = pd.DataFrame(held, index=prices.index, columns=prices.columns)

    cvec = pd.Series({c: (costs_bps or {}).get(c, default_cost_bps(c))
                      for c in prices.columns})
    gross_ret = (pos.shift(1) * r).sum(axis=1)
    turnover = pos.diff().abs()
    turnover.iloc[0] = pos.iloc[0].abs()
    cost = (turnover * cvec / 1e4).sum(axis=1) * p.cost_mult
    fin = pos.shift(1).abs().sum(axis=1) * p.financing_bps_year / 1e4 / TRADING_DAYS
    net = gross_ret - cost - fin

    warm = max(p.lookbacks) + 2 * max(p.vol_span, 120)
    sl = slice(warm, None)
    return {
        "net": net.iloc[sl], "gross": gross_ret.iloc[sl],
        "cost": cost.iloc[sl], "fin": fin.iloc[sl], "pos": pos.iloc[sl],
        "turnover": turnover.sum(axis=1).iloc[sl],
    }


# --------------------------------------------------------------------------
# Mesures de performance
# --------------------------------------------------------------------------

def sharpe(ret: pd.Series) -> float:
    ret = ret.dropna()
    sd = ret.std()
    return float(ret.mean() / sd * math.sqrt(TRADING_DAYS)) if sd > 0 else 0.0


def metrics(ret: pd.Series) -> dict:
    ret = ret.dropna()
    eq = (1 + ret).cumprod()
    years = len(ret) / TRADING_DAYS
    dd = eq / eq.cummax() - 1
    under = (dd < 0).astype(int)
    runs = under.groupby((under == 0).cumsum()).sum()
    monthly = (1 + ret).resample("ME").prod() - 1
    return {
        "Rendement annuel": eq.iloc[-1] ** (1 / years) - 1,
        "Volatilité": ret.std() * math.sqrt(TRADING_DAYS),
        "Sharpe": sharpe(ret),
        "Baisse max": dd.min(),
        "Plus longue période sous le sommet (jours)": int(runs.max()),
        "Mois positifs": (monthly > 0).mean(),
        "Pire mois": monthly.min(),
        "Années": years,
    }


def deflated_sharpe(ret: pd.Series, trial_sharpes_annual: list[float]) -> tuple[float, float]:
    """Bailey & López de Prado (2014). Retourne (probabilité que le vrai Sharpe > 0
    après correction du nombre d'essais, Sharpe annuel minimal attendu par hasard)."""
    from scipy.stats import kurtosis, norm, skew
    ret = ret.dropna()
    sr = ret.mean() / ret.std()
    T = len(ret)
    g3 = skew(ret)
    g4 = kurtosis(ret, fisher=False)
    srs = np.array(trial_sharpes_annual) / math.sqrt(TRADING_DAYS)
    N = len(srs)
    emc = 0.5772156649
    if N > 1:
        sr0 = math.sqrt(np.var(srs, ddof=1)) * (
            (1 - emc) * norm.ppf(1 - 1 / N) + emc * norm.ppf(1 - 1 / (N * math.e)))
    else:
        sr0 = 0.0
    denom = math.sqrt(max(1e-12, 1 - g3 * sr + (g4 - 1) / 4 * sr ** 2))
    z = (sr - sr0) * math.sqrt(T - 1) / denom
    return float(norm.cdf(z)), float(sr0 * math.sqrt(TRADING_DAYS))


# --------------------------------------------------------------------------
# Walk-forward
# --------------------------------------------------------------------------

def param_grid(base: Params) -> list[Params]:
    grid = []
    for buf in (0.0, 0.1, 0.2, 0.3):
        for lb in (10, 20, 40, 60, 120, 250):
            grid.append(replace(base, lookbacks=(lb,), buffer=buf))
        for lbs in ((20, 60, 120, 250), (10, 40, 160), (40, 120, 250)):
            grid.append(replace(base, lookbacks=lbs, buffer=buf))
    return grid


def walk_forward(trials: dict, train_years: int = 5) -> tuple[pd.Series, list]:
    """Chaque année, choisit le jeu de paramètres au meilleur Sharpe sur les
    `train_years` années précédentes, puis l'applique à l'année suivante."""
    df = pd.DataFrame({k: v["net"] for k, v in trials.items()}).dropna()
    years = sorted(set(df.index.year))
    pieces, choices = [], []
    for y in years:
        train = df[(df.index.year >= y - train_years) & (df.index.year < y)]
        if len(set(train.index.year)) < train_years:
            continue
        s = train.mean() / train.std()
        best = s.idxmax()
        pieces.append(df.loc[df.index.year == y, best])
        choices.append((y, best))
    return pd.concat(pieces), choices


# --------------------------------------------------------------------------
# Méta-labeling (machine learning)
# --------------------------------------------------------------------------

def build_features(prices: pd.DataFrame, p: Params, horizon: int):
    logp = np.log(prices)
    lr = logp.diff()
    vol_d = lr.ewm(span=p.vol_span, min_periods=p.vol_span).std()
    sig = trend_signal(logp, p.lookbacks)
    direction = np.sign(sig)

    feats = {}
    for n in (20, 60, 120, 250):
        feats[f"mom{n}"] = direction * (logp - logp.shift(n)) / (vol_d * math.sqrt(n))
    feats["accord"] = sig.abs()
    feats["ratio_vol"] = lr.ewm(span=20).std() / lr.ewm(span=250).std()
    feats["efficacite60"] = (logp - logp.shift(60)).abs() / lr.abs().rolling(60).sum()
    feats["ecart_moy250"] = direction * (logp - logp.rolling(250).mean()) / (vol_d * math.sqrt(250))

    cost_log = pd.Series({c: 2 * default_cost_bps(c) / 1e4 for c in prices.columns})
    fwd = logp.shift(-horizon) - logp
    label = (direction * fwd).gt(cost_log, axis=1).astype(float)
    label = label.where(direction != 0).where(fwd.notna())

    X = pd.concat({k: v.stack(future_stack=True) for k, v in feats.items()}, axis=1)
    y = label.stack(future_stack=True)
    keep = (direction.stack(future_stack=True) != 0)
    return X[keep], y[keep]


def meta_label_multiplier(prices: pd.DataFrame, p: Params, horizon: int = 20,
                          min_train_years: int = 5) -> tuple[pd.DataFrame, dict]:
    """Entraîne un modèle qui estime la probabilité qu'un signal de tendance
    rapporte plus que ses frais sur `horizon` jours. Réentraînement annuel,
    fenêtre croissante, purge de `horizon` jours avant chaque période de test."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score

    X, y = build_features(prices, p, horizon)
    dates = X.index.get_level_values(0)
    years = sorted(set(dates.year))
    first = years[0] + min_train_years
    mult = pd.Series(np.nan, index=X.index)
    aucs = {}
    for yr in years:
        if yr < first:
            continue
        test = np.asarray(dates.year == yr)
        cutoff = pd.Timestamp(yr, 1, 1) - pd.offsets.BDay(horizon + 5)
        train = np.asarray(dates < cutoff) & y.notna().to_numpy()
        if train.sum() < 2000 or test.sum() == 0:
            continue
        model = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=200,
            min_samples_leaf=200, l2_regularization=1.0, random_state=0)
        model.fit(X[train], y[train])
        prob = model.predict_proba(X[test])[:, 1]
        base_rate = y[train].mean()
        mult[test] = np.clip(prob / base_rate, 0.0, 1.5)
        yt = y[test]
        ok = yt.notna().to_numpy()
        if ok.sum() > 100 and yt[ok].nunique() == 2:
            aucs[yr] = roc_auc_score(yt[ok], prob[ok])
    return mult.unstack(), aucs


# --------------------------------------------------------------------------
# Graphiques
# --------------------------------------------------------------------------

C1, C2, C3 = "#257de0", "#f47230", "#00b894"
NEG, POS, MID = "#ec4647", "#257de0", "#efefef"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=TXT, pad=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TXT2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def make_report_figure(base: dict, wf: pd.Series, meta: pd.Series | None,
                       base_oos: pd.Series, heat: pd.DataFrame, title: str, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

    net = base["net"]
    eq = (1 + net).cumprod()
    dd = eq / eq.cummax() - 1

    fig = plt.figure(figsize=(14, 15), facecolor="white")
    gs = fig.add_gridspec(4, 2, height_ratios=[1.3, 0.6, 1, 1], hspace=0.45, wspace=0.22)
    fig.suptitle(title, x=0.06, ha="left", fontsize=14, color=TXT, y=0.995)

    ax = fig.add_subplot(gs[0, :])
    _style(ax, "Capital (base 1) — stratégie de référence, frais déduits")
    ax.plot(eq.index, eq, color=C1, lw=2, label="Net de frais")
    eq_g = (1 + base["gross"]).cumprod()
    ax.plot(eq_g.index, eq_g, color=C2, lw=2, alpha=0.9, label="Avant frais")
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    ax = fig.add_subplot(gs[1, :], sharex=fig.axes[0])
    _style(ax, "Baisse depuis le plus haut")
    ax.fill_between(dd.index, dd * 100, 0, color=NEG, alpha=0.35, lw=0)
    ax.plot(dd.index, dd * 100, color=NEG, lw=1)
    ax.set_ylabel("%", color=TXT2, fontsize=9)

    ax = fig.add_subplot(gs[2, 0])
    _style(ax, "Rendement par année (%)")
    yearly = (1 + net).resample("YE").prod() - 1
    cols = [POS if v >= 0 else NEG for v in yearly]
    ax.bar(yearly.index.year, yearly * 100, color=cols, width=0.7)
    ax.axhline(0, color="#999999", lw=0.8)

    ax = fig.add_subplot(gs[2, 1])
    _style(ax, "Sharpe glissant sur 12 mois")
    rs = net.rolling(TRADING_DAYS).mean() / net.rolling(TRADING_DAYS).std() * math.sqrt(TRADING_DAYS)
    ax.plot(rs.index, rs, color=C1, lw=1.5)
    ax.axhline(0, color="#999999", lw=0.8)

    ax = fig.add_subplot(gs[3, 0])
    _style(ax, "Hors échantillon : référence vs walk-forward vs ML")
    common = base_oos.index.intersection(wf.index)
    if meta is not None:
        common = common.intersection(meta.index)
    series = [("Référence (fixe)", base_oos, C1), ("Walk-forward", wf, C2)]
    if meta is not None:
        series.append(("Méta-labeling ML", meta, C3))
    for name, s, c in series:
        e = (1 + s.reindex(common).fillna(0)).cumprod()
        ax.plot(e.index, e, color=c, lw=2, label=f"{name} (Sharpe {sharpe(s.reindex(common)):.2f})")
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = fig.add_subplot(gs[3, 1])
    ax.set_title("Stabilité des paramètres : Sharpe net (échantillon complet)",
                 loc="left", fontsize=11, color=TXT, pad=8)
    lim = max(0.3, float(np.nanmax(np.abs(heat.to_numpy()))))
    cmap = LinearSegmentedColormap.from_list("div", [NEG, MID, POS])
    im = ax.imshow(heat.to_numpy(), cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    ax.set_xticks(range(heat.shape[1]), heat.columns, fontsize=8, color=TXT2)
    ax.set_yticks(range(heat.shape[0]), heat.index, fontsize=8, color=TXT2)
    ax.set_xlabel("Bande de non-transaction", color=TXT2, fontsize=9)
    ax.set_ylabel("Horizon de tendance", color=TXT2, fontsize=9)
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            ax.text(j, i, f"{heat.iat[i, j]:.2f}", ha="center", va="center", fontsize=8, color=TXT)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# Programme principal
# --------------------------------------------------------------------------

def fmt(m: dict) -> str:
    pct = {"Rendement annuel", "Volatilité", "Baisse max", "Mois positifs", "Pire mois"}
    lines = []
    for k, v in m.items():
        if k in pct:
            lines.append(f"  {k:<45} {v * 100:8.2f} %")
        elif isinstance(v, float):
            lines.append(f"  {k:<45} {v:8.2f}")
        else:
            lines.append(f"  {k:<45} {v:8}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["ecb", "csv", "synthetic", "random"], default="synthetic")
    ap.add_argument("--csv", help="chemin du fichier CSV (avec --source csv)")
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--target-vol", type=float, default=0.10)
    ap.add_argument("--cost-mult", type=float, default=1.0, help="multiplier les frais (ex. 2 = test pessimiste)")
    ap.add_argument("--no-ml", action="store_true", help="désactiver le méta-labeling")
    ap.add_argument("--out", default="resultats")
    a = ap.parse_args(argv)

    if a.source == "ecb":
        prices = load_ecb(a.start, DEFAULT_PAIRS)
    elif a.source == "csv":
        if not a.csv:
            ap.error("--csv est requis avec --source csv")
        prices = load_csv(a.csv)
    else:
        strength = 1.0 if a.source == "synthetic" else 0.0
        prices = synthetic_prices(DEFAULT_PAIRS, trend_strength=strength, seed=a.seed)
    os.makedirs(a.out, exist_ok=True)
    print(f"Données : {prices.shape[1]} paires, {prices.index[0].date()} -> {prices.index[-1].date()}")

    base_p = Params(target_vol=a.target_vol, cost_mult=a.cost_mult)

    # 1. Stratégie de référence (paramètres fixés a priori, pas optimisés)
    base = run_backtest(prices, base_p)

    # 2. Grille d'essais -> stabilité, walk-forward, Deflated Sharpe
    grid = param_grid(base_p)
    trials = {g.label(): run_backtest(prices, g) for g in grid}
    trial_sr = [sharpe(t["net"]) for t in trials.values()]
    wf, choices = walk_forward(trials)

    heat = pd.DataFrame(
        {buf: {lb: sharpe(trials[replace(base_p, lookbacks=(lb,), buffer=buf).label()]["net"])
               for lb in (10, 20, 40, 60, 120, 250)} for buf in (0.0, 0.1, 0.2, 0.3)})
    heat.index = [f"{i} j" for i in heat.index]

    # 3. Méta-labeling ML (hors échantillon uniquement)
    meta = None
    aucs = {}
    if not a.no_ml:
        print("Entraînement du méta-labeling (réentraînement annuel)…")
        mult, aucs = meta_label_multiplier(prices, base_p)
        meta = run_backtest(prices, base_p, size_mult=mult)["net"]
        first_oos = mult.dropna(how="all").index.min()
        meta = meta[meta.index >= first_oos]

    oos_start = wf.index.min() if meta is None else max(wf.index.min(), meta.index.min())
    base_oos = base["net"][base["net"].index >= oos_start]

    # Rapport texte
    dsr, sr_hasard = deflated_sharpe(base["net"], trial_sr)
    cost_drag = base["cost"].mean() * TRADING_DAYS
    fin_drag = base["fin"].mean() * TRADING_DAYS
    lines = [
        "=" * 70,
        f"RAPPORT — source : {a.source}",
        "=" * 70,
        "\n[1] Stratégie de référence (suivi de tendance multi-horizons, paramètres fixes)",
        fmt(metrics(base["net"])),
        f"  {'Frais de transaction (par an)':<45} {cost_drag * 100:8.2f} %",
        f"  {'Financement / swaps (par an)':<45} {fin_drag * 100:8.2f} %",
        f"  {'Rotation annuelle (x capital)':<45} {base['turnover'].mean() * TRADING_DAYS:8.1f}",
        "\n[2] Contrôle du surapprentissage",
        f"  Nombre de variantes testées                   {len(grid):8d}",
        f"  Sharpe max atteignable par hasard (estim.)    {sr_hasard:8.2f}",
        f"  Deflated Sharpe : P(vrai Sharpe > 0)          {dsr * 100:8.1f} %",
        "  -> au-dessous de 95 %, le résultat n'est pas statistiquement établi.",
        "\n[3] Comparaison hors échantillon (même période, à partir de "
        f"{oos_start.date()})",
        "  Référence fixe :", fmt(metrics(base_oos)),
        "  Walk-forward (paramètres re-choisis chaque année) :", fmt(metrics(wf[wf.index >= oos_start])),
    ]
    if meta is not None:
        lines += ["  Méta-labeling ML :", fmt(metrics(meta[meta.index >= oos_start]))]
        if aucs:
            lines.append(f"  AUC moyenne hors échantillon du modèle : {np.mean(list(aucs.values())):.3f}"
                         "  (0,50 = aucune information)")
    lines.append("\n  Paramètres choisis par le walk-forward : "
                 + ", ".join(f"{y}:{c}" for y, c in choices[-6:]) + " …")
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(a.out, f"rapport_{a.source}.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")

    fig_path = os.path.join(a.out, f"rapport_{a.source}.png")
    make_report_figure(base, wf, meta, base_oos, heat,
                       f"Backtest Forex — source : {a.source}", fig_path)
    print(f"\nGraphiques : {fig_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
