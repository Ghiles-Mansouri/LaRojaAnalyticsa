# La Roja Analytics : Espagne 2010 contre 2026

Comparaison des sélections espagnoles de la Coupe du monde 2010 et de la Coupe du monde 2026 à partir des statistiques FBref, avec une application Streamlit interactive.

**Démo en ligne : [larojaanalyticsa-jkqw3eewbqdblzr2mhn68g.streamlit.app](https://larojaanalyticsa-jkqw3eewbqdblzr2mhn68g.streamlit.app/)**

<!-- Ajouter une capture d'écran : ![Aperçu de l'application](docs/apercu.png) -->

## Questions posées

- Comment se comparent les deux générations, poste par poste ?
- Quel joueur de 2026 ressemble le plus à quel joueur de 2010 ?
- Quel onze obtient-on en choisissant les meilleurs joueurs des deux générations ?

## Données

- Source : statistiques FBref de l'Espagne (Coupe du monde 2010 et 2026), enregistrées en pages HTML dans `Data/`.
- Effectifs : 23 joueurs en 2010 et 26 en 2026, soit 49 joueurs. 42 ont joué au moins une minute et sont scorés, dont **28** atteignent le seuil de 150 minutes pour être comparés (9 défenseurs, 10 milieux, 7 attaquants, 2 gardiens).
- Les deux tournois comptent peu de matchs (7 en 2010, 8 en 2026) : c'est le point de départ de la méthode ci-dessous.

## Méthode

Un premier clustering non supervisé avait été essayé : il mélangeait gardiens, défenseurs et attaquants à partir de 5 variables bruitées et ne donnait rien d'interprétable. Il a été remplacé par une approche transparente (`Scripts/ML.py`) :

1. **Rôles.** Chaque joueur est classé GK, DEF, MID ou ATT d'après son poste FBref, avec 4 corrections manuelles (ailiers et un milieu). On ne compare que des joueurs de même rôle.
2. **Fiabilité.** Seuls les joueurs avec au moins 150 minutes sont éligibles. Leurs taux par 90 minutes sont rapprochés de la moyenne du rôle (estimation bayésienne simple, a priori équivalent à 180 minutes), pour qu'un but en 30 minutes ne devienne pas « 3 buts par 90 minutes ».
3. **Score.** Quatre composantes, converties en percentiles au sein du rôle : disponibilité (part des minutes jouées), production (buts et passes décisives par 90 minutes ; pour les gardiens, clean sheets), impact collectif (+/- par 90 minutes relatif à l'équipe ; pour les gardiens, buts encaissés) et discipline (cartons jaunes). Les pondérations par défaut dépendent du rôle et sont choisies à la main.
4. **Sosies.** Plus proche voisin dans le même rôle, entre les deux générations, avec un score de ressemblance de 0 à 100, un point commun et le plus gros écart.
5. **Onze hybride.** Meilleur onze possible en piochant dans les deux générations ; le score est recalculé dans l'application avec les pondérations choisies.

Il s'agit de statistiques descriptives et d'un plus proche voisin, pas d'un modèle prédictif.

## L'application

| Page | Contenu |
| --- | --- |
| Tableau comparatif et analyse | Indicateurs côte à côte (matchs, effectif, âge moyen, meilleur buteur, clean sheets, cartons) et analyse rédigée |
| Onze hybride 2010 × 2026 | Choix du système de jeu (4-3-3, 4-4-2 ou 3-5-2) et réglage des pondérations de 0 à 100 |
| Sosies par poste | Pour chaque joueur, son équivalent de l'autre génération |
| Explorateur de données | Tableau complet des effectifs, filtrable par génération |

## Reproduire

```bash
git clone https://github.com/Ghiles-Mansouri/LaRojaAnalyticsa.git
cd LaRojaAnalyticsa
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt

python Scripts/ML.py             # régénère Data/joueurs_scores.csv et Data/sosies.csv
streamlit run app.py
```

`python Scripts/ML.py` redonne exactement les fichiers `joueurs_scores.csv` et `sosies.csv` présents dans le dépôt.

`Scripts/CollecteFBref.py` assemble les tableaux des pages HTML FBref (`Data/page_2010.html`, `Data/page_2026.html`) en un tableau par génération. Il se lance depuis la racine du dépôt et nécessite `lxml`. Il produit des tables plus larges (67 et 76 colonnes) que les CSV `espagne_*_complet.csv` versionnés : à lancer dans une copie du dépôt pour conserver ces fichiers.

## Structure du dépôt

```
app.py                              application Streamlit
Scripts/CollecteFBref.py            assemblage des tableaux FBref
Scripts/ML.py                       rôles, scores, sosies, onze hybride
Data/                               pages HTML, tableaux et résultats (CSV)
notebooks/EDA.ipynb                 analyse exploratoire
notebooks/espagne_historique_propre.csv
requirements.txt
```

## Limites

- Très peu de matchs par tournoi : un score reste fragile, d'où le seuil de 150 minutes.
- Seulement 2 gardiens éligibles : les comparaisons de gardiens sont peu significatives.
- L'impact collectif (+/- par 90 minutes) dépend de la force de l'équipe autour du joueur et de l'adversaire.
- Les pondérations par défaut sont des choix subjectifs, modifiables dans l'application.

## Stack

Python · pandas · numpy · matplotlib · Streamlit
