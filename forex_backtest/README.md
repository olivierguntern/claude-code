# Backtest Forex — suivi de tendance diversifié

Outil d'étude. Un résultat de backtest ne garantit aucun résultat futur.

## Installation

```bash
pip install pandas numpy scipy scikit-learn matplotlib
```

## Utilisation

```bash
python backtest.py --source ecb --start 2000-01-01   # cours réels BCE (internet requis)
python backtest.py --source csv --csv cours.csv       # vos données : date + une colonne par paire
python backtest.py --source synthetic                 # marchés simulés avec faibles tendances
python backtest.py --source random                    # contrôle : marchés sans tendance
python backtest.py --source ecb --cost-mult 2         # test pessimiste : frais doublés
python backtest.py --source ecb --target-vol 0.05     # risque réduit de moitié
```

Le rapport texte et le graphique sont écrits dans `resultats/`.

## Ce que fait le système

| Étape | Détail |
|---|---|
| Signal | Moyenne des signes des rendements sur 20, 60, 120 et 250 jours |
| Taille | Inverse de la volatilité de chaque paire, portefeuille ramené à 10 % de volatilité annuelle, levier brut plafonné à 4 |
| Exécution | Position décidée à la clôture, appliquée au jour suivant ; bande de non-transaction de 20 % |
| Frais | 1 pb (majeures) à 3 pb (SEK/NOK) par aller simple, plus 0,5 %/an de financement sur le notionnel brut |
| Contrôle du surapprentissage | 36 variantes, walk-forward annuel (5 ans d'apprentissage), Deflated Sharpe Ratio |
| Machine learning | Méta-labeling par gradient boosting : probabilité qu'un signal couvre ses frais sur 20 jours ; réentraînement annuel avec purge |

## Lecture des résultats

- **Deflated Sharpe < 95 %** : le résultat peut s'expliquer par le nombre de variantes testées.
- **AUC du modèle ≈ 0,50** : le machine learning n'apporte aucune information.
- **Walk-forward nettement inférieur à la référence** : les paramètres « optimaux » du passé ne se reproduisent pas.
- **Mode `random`** : il doit donner un Sharpe nul ou négatif. Sur 8 graines, le Sharpe moyen est d'environ −0,3, ce qui correspond au coût des frais. Un résultat nettement positif signalerait une erreur dans le code.

## Limites

- Les cours BCE sont des fixings quotidiens, pas des prix exécutables.
- Le portage (différentiel de taux) n'est pas modélisé, seulement un coût de financement forfaitaire.
- Les gains et pertes en devise de cotation ne sont pas reconvertis en EUR (effet de second ordre).
