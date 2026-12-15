"""
ANALYSES COMPLÉMENTAIRES (après analyse_groupes.py)
  1. Contrôle de la fatigue pendant l'épuisement (actif vs passif)
  2. Analyses de sensibilité sur le retour au niveau initial
  3. Tableau de qualité des données par sujet

Utilisation : python complements.py chemin/vers/le/dossier
(le dossier contient resultats_<SUJET>_<CONDITION>/ et analyse_groupes/)

ATTENTION : les codes de sujets listés dans le bloc RÉGLAGES sont propres à l'étude
d'origine ; à adapter pour un autre jeu de données.

Lit resultats_*/resultats_*.xlsx (feuilles Recuperation, Fatigue_resume, Fiabilite_MVCi) et les
tendances de la MDF (feuille Tendances de MDF_epuisement_*.xlsx, produit par mdf_epuisement_biopac.py).
"""
import sys, glob, os, numpy as np, pandas as pd
from scipy import stats

# ============================ RÉGLAGES ============================
root = sys.argv[1]
SEUIL_NON_FATIGUE_PCT = -5        # perte de force MVC > -5 % : pas de fatigue mesurable
SEUIL_ECART_MVCI_PCT = 10         # écart entre les 2 MVC initiales jugé trop grand
REPETES = ["S03", "S04", "S14", "S15"]   # codes des 2 personnes testées sur les deux bras
SUJET_ETIQUETTE_INCERTAINE = "S10"       # étiquette passif/actif à confirmer
SUJET_EPUISEMENT_LONG = "S17"            # épuisement de 70 s au lieu de 60 s
# ==================================================================
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
long = pd.read_csv(os.path.join(root, "analyse_groupes", "tableau_long_20_sujets.csv"), sep=";", decimal=",")
cond = long.drop_duplicates("sujet").set_index("sujet")["condition"].to_dict()

def comparer(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    n1, n2 = len(a), len(b)
    if n1 < 3 or n2 < 3: return None
    va, vb = a.var(ddof=1), b.var(ddof=1)
    diff = a.mean() - b.mean(); se = np.sqrt(va/n1 + vb/n2)
    dfw = se**4 / ((va/n1)**2/(n1-1) + (vb/n2)**2/(n2-1)); tc = stats.t.ppf(0.975, dfw)
    sp = np.sqrt(((n1-1)*va + (n2-1)*vb)/(n1+n2-2)); g = diff/sp*(1-3/(4*(n1+n2)-9))
    return dict(n_actif=n1, n_passif=n2, moy_actif=a.mean(), sd_actif=np.sqrt(va), moy_passif=b.mean(), sd_passif=np.sqrt(vb),
                diff_actif_moins_passif=diff, IC95_bas=diff-tc*se, IC95_haut=diff+tc*se,
                p_welch=stats.ttest_ind(a, b, equal_var=False).pvalue,
                p_mannwhitney=stats.mannwhitneyu(a, b, alternative="two-sided").pvalue, g_hedges=g)

def classeurs():
    """Un classeur resultats_<SUJET>_<CONDITION>.xlsx par sujet (produit par analyse_complete_v2.py)."""
    return sorted(glob.glob(os.path.join(root, "resultats_*", "resultats_*.xlsx")))


def lire_classeur(f):
    """Feuilles du classeur ; les tendances de la MDF viennent de la feuille MDF_epuisement_tendances
    si elle existe, sinon de la feuille Tendances de MDF_epuisement_*.xlsx (mdf_epuisement_biopac.py)."""
    x = pd.read_excel(f, sheet_name=None)
    if "MDF_epuisement_tendances" not in x:
        mdf_f = glob.glob(os.path.join(os.path.dirname(f), "MDF_epuisement_*.xlsx"))
        if not mdf_f:
            raise SystemExit(f"Pas de tendances MDF pour {f} : lance mdf_epuisement_biopac.py pour ce sujet.")
        x["MDF_epuisement_tendances"] = pd.read_excel(mdf_f[0], sheet_name="Tendances")
    return x


# ---------- 1. Contrôle de la fatigue pendant l'épuisement ----------
rows = []
for f in classeurs():
    x = lire_classeur(f); s = x["Fatigue_resume"]["sujet"].iloc[0]
    t = x["MDF_epuisement_tendances"].set_index("indicateur")
    fr = x["Fatigue_resume"].iloc[0]
    rows.append({"sujet": s, "condition": cond[s], "duree_epuisement_s": fr["duree_analysee_s"],
                 "perte_force_MVC_%": x["Recuperation"].query("indicateur=='MVC_pic_force_kg'")["variation_epuisement_%"].iloc[0],
                 "var_force_epuisement_%": t.loc["force_moyenne_kg", "variation_%"],
                 "var_MDF_epuisement_%": t.loc["MDF_Hz", "variation_%"],
                 "var_MNF_epuisement_%": t.loc["MNF_Hz", "variation_%"],
                 "var_RMS_epuisement_%": t.loc["RMS_EMG_mV", "variation_%"],
                 "pente_MDF_Hz_par_10s": t.loc["MDF_Hz", "pente_pour_10s"]})
fat = pd.DataFrame(rows).sort_values("sujet")
res = []
for c in [c for c in fat.columns if c not in ("sujet", "condition")]:
    r = comparer(fat.loc[fat.condition=="actif", c], fat.loc[fat.condition=="passif", c])
    if r: res.append({"variable": c, **r})
controle = pd.DataFrame(res)
print(controle.round(3).to_string(index=False))
print("\nDurées d'épuisement différentes de 60 s :", fat.loc[fat.duree_epuisement_s != 60, ["sujet","duree_epuisement_s"]].values.tolist())

# ---------- 2. Analyses de sensibilité ----------
ind_cle = ["MVC_pic_force_kg", "explosif_RFD_0_200_kg_s", "MVC_MDF_Hz", "MVC_RMS_EMG_mV"]
perte = long[long.indicateur=="MVC_pic_force_kg"].set_index("sujet")["variation_epuisement_%"]
ecart = {}
for f in classeurs():
    z = pd.read_excel(f, sheet_name="Fiabilite_MVCi"); ecart[z["sujet"].iloc[0]] = z["ecart_entre_les_deux_%"].iloc[0]
non_fatigues = [s for s, v in perte.items() if v > SEUIL_NON_FATIGUE_PCT]
repetes = REPETES
peu_fiables = [s for s, v in ecart.items() if v >= SEUIL_ECART_MVCI_PCT]
scen = {
  "1. Analyse principale (20 sujets)": (set(), {}),
  f"2. Sans les sujets non fatigués ({', '.join(non_fatigues)} : perte de force < 5 %)": (set(non_fatigues), {}),
  f"3. Sans les 2 personnes testées 2 fois ({', '.join(repetes)})": (set(repetes), {}),
  f"4. {SUJET_ETIQUETTE_INCERTAINE} comptée comme passive (étiquette incertaine)": (set(), {SUJET_ETIQUETTE_INCERTAINE: "passif"}),
  f"5. Seulement MVC initiales fiables (écart < 10 % ; exclus : {', '.join(peu_fiables)})": (set(peu_fiables), {}),
}
sens = []
for nom, (excl, swap) in scen.items():
    d = long[~long.sujet.isin(excl)].copy()
    for s, c in swap.items(): d.loc[d.sujet == s, "condition"] = c
    for ind in ind_cle:
        x = d[d.indicateur == ind]
        r = comparer(x.loc[x.condition=="actif", "retour_au_initial_%"], x.loc[x.condition=="passif", "retour_au_initial_%"])
        if r: sens.append({"scenario": nom, "indicateur": ind, **r})
sens = pd.DataFrame(sens)
print("\n", sens[sens.indicateur=="MVC_pic_force_kg"][["scenario","n_actif","n_passif","moy_actif","moy_passif","diff_actif_moins_passif","IC95_bas","IC95_haut","p_welch","p_mannwhitney","g_hedges"]].round(2).to_string(index=False))
print("\n", sens[sens.indicateur=="explosif_RFD_0_200_kg_s"][["scenario","n_actif","n_passif","diff_actif_moins_passif","p_welch","p_mannwhitney","g_hedges"]].round(2).to_string(index=False))

# ---------- 3. Qualité des données ----------
mv = long[long.indicateur=="MVC_pic_force_kg"].set_index("sujet")
q = pd.DataFrame({"condition": mv["condition"], "sexe": mv["sexe"], "age": mv["age"], "MVC_initiale_kg": mv["initial"],
                  "ecart_entre_les_2_MVCi_%": pd.Series(ecart), "perte_force_apres_epuisement_%": mv["variation_epuisement_%"],
                  "retour_force_%": mv["retour_au_initial_%"]})
nan = long[long.indicateur=="explosif_EMD_ms"].set_index("sujet")[["initial","post_epuisement","post_pause"]].isna().any(axis=1)
q["EMD_valeur_manquante"] = nan
q["points_d_attention"] = ""
for s in q.index:
    n = []
    if s in non_fatigues: n.append("pas de fatigue mesurable sur la MVC (perte < 5 %)")
    if q.loc[s, "ecart_entre_les_2_MVCi_%"] >= SEUIL_ECART_MVCI_PCT: n.append("2 MVC initiales qui diffèrent de 10 % ou plus")
    if q.loc[s, "MVC_initiale_kg"] < 6: n.append("MVC initiale très faible")
    if q.loc[s, "retour_force_%"] > 110 or q.loc[s, "retour_force_%"] < 75: n.append("retour de force extrême")
    if s in repetes: n.append("même personne testée sur les deux bras")
    if s == SUJET_ETIQUETTE_INCERTAINE: n.append("étiquette passif/actif à confirmer")
    if s == SUJET_EPUISEMENT_LONG: n.append("épuisement de 70 s au lieu de 60 s")
    if q.loc[s, "EMD_valeur_manquante"]: n.append("EMD manquante à un moment")
    q.loc[s, "points_d_attention"] = " ; ".join(n)
q.index.name = "sujet"
q = q.reset_index().sort_values("sujet")
print("\n", q.round(1).to_string(index=False))

out = os.path.join(root, "analyse_groupes", "analyses_complementaires.xlsx")
with pd.ExcelWriter(out) as w:
    controle.to_excel(w, sheet_name="Controle_fatigue", index=False)
    fat.to_excel(w, sheet_name="Fatigue_par_sujet", index=False)
    sens.to_excel(w, sheet_name="Sensibilite", index=False)
    q.to_excel(w, sheet_name="Qualite_donnees", index=False)
print("\nécrit :", out)
