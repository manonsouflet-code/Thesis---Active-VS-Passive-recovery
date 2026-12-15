# Analyse de la récupération musculaire : pause active vs passive (EMG + force, Biopac)

Code d'analyse du mémoire **[Évaluation de la récupération neuromusculaire du biceps brachial : Impact des stratégies de récupération active et passive]** ([Manon SOUFLET], [Deusto], 2026).

## But du projet

Comparer deux types de pause (**active** vs **passive**) après un exercice d'épuisement de l'avant-bras.
Plan : 20 sujets différents, 2 groupes indépendants (10 actifs / 10 passifs). Le code mesure, à partir
des enregistrements Biopac Student Lab (force + EMG brut) :

- les contractions maximales volontaires (MVC) : pic de force, RMS EMG, fréquence médiane (MDF) ;
- les contractions explosives : pic, RFD, délai électromécanique (EMD) ;
- la fatigue pendant l'épuisement (force, RMS, MDF, MNF) ;
- la récupération (perte après épuisement, retour au niveau initial) puis la comparaison actif vs passif
  (test de Welch, Mann-Whitney, IC 95 %, g de Hedges, correction de Holm, ANCOVA).

## Données : non publiées

**Les données brutes et les résultats individuels ne sont pas publiés pour protéger les participants**
(données de santé de personnes identifiables). Seul le code est fourni, avec un jeu de données
**fictif** (signal simulé, sans valeur physiologique) qui permet de vérifier que le code tourne.
Les sujets sont désignés par des codes anonymes (S01, S02…).

## Installation

Python 3.10 ou plus récent.

```bash
pip install -r requirements.txt
```

### Versions

Résultats du mémoire obtenus avec : Python **[3.11.5]**, NumPy **[1.26.4]**, pandas **[2.1.4]**, SciPy **[1.11.4]**,
statsmodels **[0.14.1]**, Matplotlib **[3.8.2]**, openpyxl **[3.1.2]**.

## Ordre d'exécution

| Étape | Script | Entrée | Sortie |
|---|---|---|---|
| 1. Préparation | *[à compléter : export Biopac `.txt`, un fichier par sujet, nommé avec le code anonyme]* | | `signal_<code>.txt` (temps, force, EMG brut) |
| 2a. Analyse par sujet | `scripts/analyse_complete_v2.py` | un `.txt` | `resultats_<SUJET>_<CONDITION>/` (CSV, Excel, figures) |
| 2b. MDF pendant l'épuisement | `scripts/mdf_epuisement_biopac.py` | le même `.txt` | `MDF_epuisement_*.csv/.xlsx`, figure, dans le même dossier |
| 3. Analyse par groupes | `scripts/analyse_groupes.py` | tous les `resultats_*` + `sujets.csv` | `analyse_groupes/` (tests, ANCOVA, figures) |
| 4. Compléments | `scripts/complements.py` | les sorties des étapes 2 et 3 | `analyse_groupes/analyses_complementaires.xlsx` |

Les étapes 2a et 2b se lancent **une fois par sujet** (régler `FICHIER`, `SUJET`, `CONDITION` en tête du script).
`sujets.csv` (colonnes `sujet;sexe;age`, séparateur `;`) est requis par les étapes 3 et 4 ; il n'est pas publié.

```bash
python scripts/analyse_groupes.py chemin/vers/le/dossier
python scripts/complements.py     chemin/vers/le/dossier
```

## Démonstration (données fictives)

```bash
python demo/run_demo.py
```

Génère 6 sujets simulés, lance les étapes 2 à 4 et écrit les résultats dans `demo/sortie_demo/`.

## Où régler les paramètres

Tous les réglages sont dans le bloc `RÉGLAGES` en tête de chaque script.

- **Fenêtres de phases** : `PHASES` dans `analyse_complete_v2.py` (début et fin en secondes de chaque MVC, série
  d'explosives et épuisement). Mettre `APERCU_SEULEMENT = True` pour visualiser le signal et relever les temps.
  La période d'épuisement de `mdf_epuisement_biopac.py` (`T_DEBUT`, `T_FIN`) doit rester identique.
- **Détection des explosives** : `NB_EXPLOSIVES`, `PROMINENCES_ESSAYEES`, `FRACTION_ONSET`,
  `SEUILS_EMG_ECARTS_TYPES`, `DUREE_MIN_EMG_MS`, `TEMPS_AU_PIC_MAX_MS`, `EMD_MIN_MS`, `EMD_MAX_MS`.
  `EXCLURE` permet d'écarter à la main une contraction après contrôle des figures.
- **Fenêtres de fatigue** : `FENETRE_FATIGUE_S` (analyse_complete_v2), `FENETRE_S`, `RECOUVREMENT`,
  `BANDE_HZ` (mdf_epuisement_biopac).
- **Indicateurs principal / secondaires** : `INDICATEUR_PRINCIPAL`, `SECONDAIRES` dans `analyse_groupes.py`
  (fixés avant de regarder les résultats).
- **Seuils des analyses de sensibilité** : `SEUIL_NON_FATIGUE_PCT`, `SEUIL_ECART_MVCI_PCT` et les codes
  de sujets listés dans `complements.py`. **Ces codes sont propres à l'étude d'origine** et sont à adapter.

## Version

Version utilisée pour les résultats du mémoire : **v1.0** — [lien de la release GitHub].

## Licence

MIT, voir `LICENSE`. Citer l'auteur en cas de réutilisation.
