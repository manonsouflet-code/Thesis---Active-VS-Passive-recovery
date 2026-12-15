"""
ANALYSE DES GROUPES : récupération PASSIVE vs ACTIVE
Plan : 20 sujets différents, 2 groupes indépendants (10 passifs / 10 actifs), conditions randomisées.

Ce script :
  1. lit le tableau "Recuperation" de chaque dossier  resultats_<SUJET>_<CONDITION>/
  2. empile les 20 sujets en un seul tableau (une ligne = un sujet x un indicateur)
  3. calcule, pour chaque indicateur, 4 résultats :
       - initial               : valeur de départ (vérifie que les groupes sont comparables)
       - post_exh_%            : niveau juste après l'épuisement, en % de l'initial (la fatigue est-elle la même ?)
       - retour_au_initial_%   : niveau après la pause, en % de l'initial  (RÉSULTAT PRINCIPAL)
       - gain_pause_pts        : points de % regagnés pendant la pause (post-pause - post-épuisement)
  4. compare actif vs passif : test de Welch + Mann-Whitney, différence avec IC 95 %,
     g de Hedges, taille d'effet par rangs, correction de Holm
  5. ANCOVA optionnelle (si statsmodels est installé), avec ou sans le sexe
  6. enregistre tableaux (CSV + Excel) et figures dans le dossier  analyse_groupes/

Utilisation :  python analyse_groupes.py                (cherche les dossiers resultats_* dans le dossier courant)
               python analyse_groupes.py chemin/vers/le/dossier

Fichier optionnel  sujets.csv  (séparateur ; ou ,) avec les colonnes :  sujet ; sexe ; age
    -> permet de vérifier l'équilibre des groupes (sexe, âge) et d'ajuster sur le sexe.

Installation : pip install -r requirements.txt  (voir le README)
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# ============================ RÉGLAGES ============================
RACINE = sys.argv[1] if len(sys.argv) > 1 else "."
SORTIE = os.path.join(RACINE, "analyse_groupes")
FICHIER_SUJETS = os.path.join(RACINE, "sujets.csv")    # optionnel

# Indicateurs choisis AVANT de regarder les résultats (noms = colonne "indicateur" de Recuperation)
INDICATEUR_PRINCIPAL = "MVC_pic_force_kg"
SECONDAIRES = ["explosif_RFD_0_200_kg_s", "MVC_MDF_Hz", "MVC_RMS_EMG_mV"]
# tous les autres indicateurs sont traités comme "exploratoires"

RESULTATS = ["initial", "post_exh_%", "retour_au_initial_%", "gain_pause_pts"]
RESULTAT_CLE = "retour_au_initial_%"
# ==================================================================

os.makedirs(SORTIE, exist_ok=True)
COUL = {"actif": "tab:green", "passif": "tab:orange"}


# ---------- 1. Chargement ----------
def lire_dossier(dossier, fichiers):
    xlsx = [f for f in fichiers if f.lower().endswith(".xlsx") and f.startswith("resultats_")]
    if xlsx:
        return pd.read_excel(os.path.join(dossier, xlsx[0]), sheet_name="Recuperation")
    if "Recuperation.csv" in fichiers:
        return pd.read_csv(os.path.join(dossier, "Recuperation.csv"), sep=";", decimal=",")
    return None


morceaux = []
for dossier, _, fichiers in os.walk(RACINE):
    if os.path.basename(dossier).startswith("resultats_"):
        try:
            d = lire_dossier(dossier, fichiers)
        except Exception as e:
            print(f"! Lecture impossible dans {dossier} : {e}")
            continue
        if d is None:
            print(f"! Pas de tableau 'Recuperation' dans {dossier}")
            continue
        morceaux.append(d)

if not morceaux:
    raise SystemExit("Aucun dossier resultats_<SUJET>_<CONDITION> avec un tableau 'Recuperation' trouvé.\n"
                     f"Dossier de recherche : {os.path.abspath(RACINE)}")

df = pd.concat(morceaux, ignore_index=True)
df["sujet"] = df["sujet"].astype(str).str.strip()
cond = df["condition"].astype(str).str.strip().str.lower()
df["condition"] = cond.map({"passive": "passif", "passif": "passif", "active": "actif", "actif": "actif"})
if df["condition"].isna().any():
    print("! Conditions non reconnues (lignes ignorées) :",
          sorted(cond[df["condition"].isna()].unique()))
    df = df.dropna(subset=["condition"])
for c in ["initial", "post_epuisement", "post_pause", "retour_au_initial_%"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.drop_duplicates(["sujet", "indicateur"], keep="last")

# Sujet présent dans les deux conditions ? (le plan prévoit des sujets différents)
double = df.groupby("sujet")["condition"].nunique()
if (double > 1).any():
    print("! Sujets présents dans les deux conditions :", list(double[double > 1].index),
          "-> le plan prévoit des sujets différents, vérifie les noms.")

# Résultats dérivés
df["post_exh_%"] = df["post_epuisement"] / df["initial"] * 100
df["gain_pause_pts"] = df["retour_au_initial_%"] - df["post_exh_%"]
df["famille"] = df["indicateur"].map(
    lambda i: "principal" if i == INDICATEUR_PRINCIPAL else ("secondaire" if i in SECONDAIRES else "exploratoire"))

n_par_groupe = df.groupby("condition")["sujet"].nunique()
print("\nSujets par groupe :", n_par_groupe.to_dict())
if INDICATEUR_PRINCIPAL not in set(df["indicateur"]):
    print(f"! L'indicateur principal '{INDICATEUR_PRINCIPAL}' est introuvable. Indicateurs disponibles :")
    print("  ", sorted(df["indicateur"].unique()))

# Métadonnées optionnelles
meta = None
if os.path.exists(FICHIER_SUJETS):
    meta = pd.read_csv(FICHIER_SUJETS, sep=None, engine="python", decimal=",")
    meta.columns = [c.strip().lower() for c in meta.columns]
    meta["sujet"] = meta["sujet"].astype(str).str.strip()
    df = df.merge(meta, on="sujet", how="left")
    print("Métadonnées lues :", list(meta.columns))
else:
    print("(Pas de sujets.csv : l'équilibre des groupes en sexe et en âge ne sera pas vérifié.)")


# ---------- 2. Outils statistiques ----------
def holm(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    ordre = np.argsort(pv)
    adj = np.empty(len(pv))
    cummax = 0.0
    for rang, i in enumerate(ordre):
        cummax = max(cummax, (len(pv) - rang) * pv[i])
        adj[i] = min(1.0, cummax)
    out[ok] = adj
    return out


def comparer(a, b):
    """a = actif, b = passif. Différence = actif - passif."""
    a, b = a.dropna().to_numpy(float), b.dropna().to_numpy(float)
    n1, n2 = len(a), len(b)
    if n1 < 3 or n2 < 3:
        return None
    va, vb = a.var(ddof=1), b.var(ddof=1)
    diff = a.mean() - b.mean()
    se = np.sqrt(va / n1 + vb / n2)
    if se == 0:
        return None
    dfw = se ** 4 / ((va / n1) ** 2 / (n1 - 1) + (vb / n2) ** 2 / (n2 - 1))
    tcrit = stats.t.ppf(0.975, dfw)
    p_welch = stats.ttest_ind(a, b, equal_var=False).pvalue
    mw = stats.mannwhitneyu(a, b, alternative="two-sided")
    sp = np.sqrt(((n1 - 1) * va + (n2 - 1) * vb) / (n1 + n2 - 2))
    d = diff / sp if sp > 0 else np.nan
    g = d * (1 - 3 / (4 * (n1 + n2) - 9))
    se_g = np.sqrt((n1 + n2) / (n1 * n2) + g ** 2 / (2 * (n1 + n2)))
    return {
        "n_actif": n1, "n_passif": n2,
        "moy_actif": a.mean(), "sd_actif": np.sqrt(va), "med_actif": np.median(a),
        "moy_passif": b.mean(), "sd_passif": np.sqrt(vb), "med_passif": np.median(b),
        "diff_actif_moins_passif": diff,
        "IC95_bas": diff - tcrit * se, "IC95_haut": diff + tcrit * se,
        "p_welch": p_welch, "p_mannwhitney": mw.pvalue,
        "g_hedges": g, "g_IC95_bas": g - 1.96 * se_g, "g_IC95_haut": g + 1.96 * se_g,
        "r_rang_biserial": 2 * mw.statistic / (n1 * n2) - 1,
        "shapiro_p_actif": stats.shapiro(a).pvalue,
        "shapiro_p_passif": stats.shapiro(b).pvalue,
    }


def ancova(d, avec_sexe):
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        return None
    dd = d.rename(columns={"post_exh_%": "post_exh", "retour_au_initial_%": "retour"})
    cols = ["retour", "post_exh", "condition"] + (["sexe"] if avec_sexe else [])
    dd = dd.dropna(subset=cols)
    if len(dd) < 8 or dd["condition"].nunique() < 2:
        return None
    formule = "retour ~ C(condition, Treatment(reference='passif')) + post_exh"
    if avec_sexe:
        formule += " + C(sexe)"
    try:
        m = smf.ols(formule, data=dd).fit()
    except Exception:
        return None
    nom = next((k for k in m.params.index if "T.actif" in k), None)
    if nom is None:
        return None
    ic = m.conf_int().loc[nom]
    return {"n": int(m.nobs), "effet_actif_vs_passif_pts": m.params[nom],
            "IC95_bas": ic[0], "IC95_haut": ic[1], "p": m.pvalues[nom]}


# ---------- 3. Tests par indicateur ----------
lignes = []
for ind, d in df.groupby("indicateur"):
    a_ = d[d["condition"] == "actif"]
    p_ = d[d["condition"] == "passif"]
    for res in RESULTATS:
        r = comparer(a_[res], p_[res])
        if r is None:
            continue
        lignes.append({"indicateur": ind, "famille": d["famille"].iloc[0], "resultat": res, **r})
tests = pd.DataFrame(lignes)

if tests.empty:
    raise SystemExit("Pas assez de données (au moins 3 sujets par groupe) pour comparer les groupes.")

# Correction de Holm : à l'intérieur de chaque résultat, sur les indicateurs non principaux
for col, nouv in [("p_welch", "p_welch_holm"), ("p_mannwhitney", "p_mw_holm")]:
    tests[nouv] = np.nan
    for res in RESULTATS:
        m = (tests["resultat"] == res) & (tests["famille"] != "principal")
        tests.loc[m, nouv] = holm(tests.loc[m, col])

ordre_fam = {"principal": 0, "secondaire": 1, "exploratoire": 2}
tests = tests.sort_values(["famille", "indicateur", "resultat"],
                          key=lambda s: s.map(ordre_fam) if s.name == "famille" else s).reset_index(drop=True)

# ANCOVA : retour au niveau initial ~ groupe + niveau post-épuisement (+ sexe)
anc = []
for ind, d in df.groupby("indicateur"):
    for avec_sexe in ([False, True] if "sexe" in df.columns else [False]):
        r = ancova(d, avec_sexe)
        if r:
            anc.append({"indicateur": ind, "famille": d["famille"].iloc[0],
                        "ajuste_sur_sexe": avec_sexe, **r})
ancova_df = pd.DataFrame(anc)

# Équilibre des groupes (sexe, âge)
equilibre = []
if meta is not None:
    base = df.drop_duplicates("sujet")
    if "sexe" in base.columns:
        tab = pd.crosstab(base["condition"], base["sexe"])
        print("\nRépartition du sexe par groupe :\n", tab)
        if tab.shape == (2, 2):
            equilibre.append({"variable": "sexe (Fisher exact)", "p": stats.fisher_exact(tab.values)[1]})
    if "age" in base.columns:
        a_age = pd.to_numeric(base.loc[base["condition"] == "actif", "age"], errors="coerce").dropna()
        p_age = pd.to_numeric(base.loc[base["condition"] == "passif", "age"], errors="coerce").dropna()
        if len(a_age) > 2 and len(p_age) > 2:
            equilibre.append({"variable": f"age (moy actif {a_age.mean():.1f} / passif {p_age.mean():.1f})",
                              "p": stats.ttest_ind(a_age, p_age, equal_var=False).pvalue})
equilibre = pd.DataFrame(equilibre)


# ---------- 4. Sauvegarde ----------
def csv(d, nom):
    d.to_csv(os.path.join(SORTIE, nom), index=False, sep=";", decimal=",")


csv(df, "tableau_long_20_sujets.csv")
csv(tests, "tests_actif_vs_passif.csv")
if len(ancova_df):
    csv(ancova_df, "ancova.csv")
if len(equilibre):
    csv(equilibre, "equilibre_groupes.csv")
try:
    with pd.ExcelWriter(os.path.join(SORTIE, "analyse_groupes.xlsx")) as w:
        tests.to_excel(w, sheet_name="Tests", index=False)
        if len(ancova_df):
            ancova_df.to_excel(w, sheet_name="ANCOVA", index=False)
        if len(equilibre):
            equilibre.to_excel(w, sheet_name="Equilibre_groupes", index=False)
        df.to_excel(w, sheet_name="Tableau_long", index=False)
except ImportError:
    print("(Pour avoir aussi un fichier Excel : pip install openpyxl)")


# ---------- 5. Figures ----------
def figure(ind, d):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.3))
    x = [0, 1, 2]
    for _, r in d.iterrows():
        ax1.plot(x, [100, r["post_exh_%"], r["retour_au_initial_%"]],
                 color=COUL[r["condition"]], alpha=0.3, lw=1)
    for g, dg in d.groupby("condition"):
        m = [100, dg["post_exh_%"].mean(), dg["retour_au_initial_%"].mean()]
        ax1.plot(x, m, "o-", color=COUL[g], lw=2.6, label=f"{g} (n={dg['sujet'].nunique()})")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Initial", "Post-épuisement", "Post-pause"])
    ax1.set_ylabel("% de la valeur initiale")
    ax1.set_title("Trajectoires (fines : sujets, épaisses : moyennes)", fontsize=9)
    ax1.legend()
    ax1.grid(alpha=0.3)

    groupes = ["passif", "actif"]
    data = [d.loc[d["condition"] == g, "retour_au_initial_%"].dropna() for g in groupes]
    ax2.boxplot(data, showfliers=False)
    ax2.set_xticklabels(groupes)
    rng = np.random.default_rng(0)
    for i, (g, v) in enumerate(zip(groupes, data), start=1):
        ax2.scatter(i + rng.uniform(-0.08, 0.08, len(v)), v, color=COUL[g], zorder=3)
    ax2.axhline(100, ls="--", color="gray", lw=1)
    ax2.set_ylabel("Post-pause, % de la valeur initiale")
    ax2.set_title("Retour au niveau initial", fontsize=9)
    ax2.grid(alpha=0.3)
    fig.suptitle(ind)
    fig.tight_layout()
    fig.savefig(os.path.join(SORTIE, f"fig_{ind}.png"), dpi=130)
    plt.close(fig)


for ind in [INDICATEUR_PRINCIPAL] + SECONDAIRES:
    d = df[df["indicateur"] == ind].dropna(subset=["post_exh_%", "retour_au_initial_%"])
    if len(d) >= 4:
        figure(ind, d)

# ---------- 6. Résumé console ----------
pd.set_option("display.width", 200)
print("\n=== Résultat principal : " + INDICATEUR_PRINCIPAL + " ===")
p = tests[(tests["indicateur"] == INDICATEUR_PRINCIPAL)]
cols = ["resultat", "moy_actif", "sd_actif", "moy_passif", "sd_passif", "diff_actif_moins_passif",
        "IC95_bas", "IC95_haut", "p_welch", "p_mannwhitney", "g_hedges"]
if len(p):
    print(p[cols].round(3).to_string(index=False))
    pf = p[p["resultat"] == "post_exh_%"]
    if len(pf):
        print(f"\nContrôle de la fatigue : niveau post-épuisement actif {pf['moy_actif'].iloc[0]:.1f} % "
              f"vs passif {pf['moy_passif'].iloc[0]:.1f} % de l'initial "
              f"(p Welch = {pf['p_welch'].iloc[0]:.3f}).")
        if min(pf["moy_actif"].iloc[0], pf["moy_passif"].iloc[0]) > 95:
            print("  Attention : la perte de force est inférieure à 5 % : la fatigue induite est faible, "
                  "la récupération est difficile à interpréter.")
else:
    print("Indicateur principal absent des tests.")

print("\n=== Secondaires et exploratoires : retour au niveau initial (p corrigés par Holm) ===")
s = tests[(tests["resultat"] == RESULTAT_CLE) & (tests["famille"] != "principal")]
if len(s):
    print(s[["indicateur", "famille", "moy_actif", "moy_passif", "diff_actif_moins_passif",
             "p_welch", "p_welch_holm", "p_mannwhitney", "p_mw_holm", "g_hedges"]].round(3).to_string(index=False))

if len(ancova_df):
    print("\n=== ANCOVA (effet actif vs passif en points de %, ajusté sur le niveau post-épuisement) ===")
    print(ancova_df[ancova_df["famille"] != "exploratoire"].round(3).to_string(index=False))

print("\nRappel : avec 10 sujets par groupe, seul un effet très marqué (d d'environ 1,3 ou plus) "
      "a 80 % de chances d'être détecté.\nUne p-value > 0,05 signifie donc 'pas de différence "
      "détectée avec cet effectif', pas 'pas de différence'.")
print(f"\nTout est enregistré dans : {os.path.abspath(SORTIE)}")
