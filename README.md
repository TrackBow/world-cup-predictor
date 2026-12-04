# World Cup 2026 Predictor

Prédiction de la Coupe du monde 2026 à partir de l'historique des matchs internationaux depuis 1872 : classement Elo de chaque nation, forme récente, régression logistique pour estimer l'issue d'un match, puis **10 000 simulations de Monte-Carlo** de la phase à élimination directe.

![Chances de remporter la Coupe du monde 2026](docs/captures/chances_victoire.png)

## Prédiction contre réalité

Prédiction calculée le 30 juin 2026, à l'issue de la phase de groupes (données arrêtées au 29 juin).

| Équipe | Rang prédit | Probabilité de titre prédite | Résultat réel |
|---|---|---|---|
| Argentine | 1er | 25,8 % | Finaliste |
| Espagne | 2e | 24,1 % | **Championne** (1-0 a.p. contre l'Argentine) |
| France | 3e | 18,0 % | Demi-finaliste |
| Angleterre | 6e | 4,6 % | Demi-finaliste, 3e |

Les deux favoris du modèle ont joué la finale, et ses trois premiers favoris ont tous atteint le dernier carré.

Il s'agit d'une prédiction probabiliste évaluée sur un seul tournoi : le modèle ne donnait que 24 % de chances à l'Espagne, et un seul tournoi ne suffit pas à valider un modèle. Le résultat montre surtout que le classement des forces en présence était cohérent.

## Performance du modèle de match

| | Précision |
|---|---|
| Régression logistique (6 variables) | **58,9 %** |
| Référence : toujours prédire une victoire à domicile | 47,7 % |

Évaluée sur 2 385 matchs (20 % des matchs depuis 2014), sur trois classes : victoire, nul, défaite.

## Méthode

1. **Données** : résultats des matchs internationaux depuis 1872 ([martj42/international_results](https://github.com/martj42/international_results)), téléchargés automatiquement.
2. **Classement Elo** recalculé match après match, pondéré par l'importance de la compétition (Coupe du monde, phases finales continentales, qualifications, amicaux) et par l'écart de buts, avec un avantage de 100 points pour l'équipe à domicile.
3. **Forme récente** : gain ou perte d'Elo, buts marqués et encaissés sur les 5 derniers matchs.
4. **Régression logistique** (scikit-learn, variables standardisées) entraînée sur les matchs depuis 2014 : elle donne les probabilités de victoire, de nul et de défaite.
5. **Monte-Carlo** : le tableau final, des seizièmes de finale jusqu'à la finale, est simulé 10 000 fois. En élimination directe, la probabilité de nul est répartie entre les deux équipes au prorata de leurs chances de victoire.

## Limites connues

- **Les matchs nuls ne sont presque jamais prédits** (rappel proche de 0 %) : le modèle choisit toujours le résultat le plus probable, et le nul l'est rarement. C'est sans conséquence en élimination directe, mais à améliorer pour la phase de groupes.
- **Découpage aléatoire entre entraînement et test** : un découpage chronologique (entraîner sur le passé, tester sur les matchs les plus récents) serait plus rigoureux.
- **Les États-Unis sont sous-estimés** : l'équipe est nommée « USA » dans le tableau, mais « United States » dans les données. Ses statistiques sont donc remplacées par des valeurs par défaut.
- **Quatre seizièmes de finale avaient déjà été joués** au moment de la prédiction : leurs résultats ont légèrement modifié l'Elo des équipes concernées, mais la simulation rejoue tous les seizièmes.

## Installation

```powershell
git clone https://github.com/TrackBow/world-cup-predictor.git
cd world-cup-predictor
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Utilisation

```powershell
python monte_carlo_simulation.py   # 10 000 simulations, tableau des probabilités par tour
python plot_predictions.py         # graphique -> data/processed/chances_victoire.png
streamlit run app.py               # interface web : prédiction d'un match entre deux équipes
```

Au premier lancement, les données sont téléchargées dans `data/raw/` et les variables calculées dans `data/processed/`.

## Structure

```
main.py                    # pipeline : téléchargement, calcul des variables, entraînement
src/data_loader.py         # téléchargement des résultats internationaux
src/features.py            # classement Elo et forme récente
src/model.py               # régression logistique et évaluation
monte_carlo_simulation.py  # simulation du tableau final
simulate_tournament.py     # simulation d'un seul tableau, tour par tour
plot_predictions.py        # graphique des chances de titre
app.py                     # interface Streamlit de prédiction de match
```
