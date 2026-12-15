"""
ANALYSE COMPLÈTE D'UN TEST (Biopac Student Lab, export texte) - version 2
(détection des contractions explosives adaptée à tous les sujets, rapides ou lents)
Colonnes attendues : temps | force (kg) | EMG brut (mV)  (les colonnes EMG abs / lissé, si présentes, sont ignorées)

Ce script produit, pour UN test (un sujet, une condition) :
  - MVC : pic de force, RMS EMG, MDF, rapport force/EMG
  - Explosives : pic, temps au pic, RFD (0-50/100/200 ms), RMS précoce, EMD,
    avec un drapeau "a_verifier" sur les détections douteuses
  - Épuisement : force, RMS, MDF toutes les 5 s + pentes
  - Indicateurs de récupération (perte après épuisement, part récupérée,
    retour au niveau initial) pour toutes les variables
  - Fiabilité des deux MVC initiales
  - Des figures de contrôle (vue générale, zoom sur chaque contraction
    explosive, fenêtres d'analyse des MVC, épuisement)

Tout est enregistré dans un dossier  resultats_<SUJET>_<CONDITION>/
Les tableaux contiennent les colonnes "sujet" et "condition" : tu pourras donc
empiler plus tard les résultats de tous tes sujets (actif / passif).

Installation : pip install -r requirements.txt  (voir le README)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, iirnotch, find_peaks, welch
from scipy.stats import linregress
from matplotlib.ticker import AutoMinorLocator

# ============================ RÉGLAGES ============================
FICHIER = "mon_fichier.txt"      # <-- nom exact du fichier .txt exporté de Biopac
SUJET = ""               # <-- CODE ANONYME du sujet (ex. "S01"), jamais le nom réel
CONDITION = ""            # <-- "passive" ou "active"

# Réglages du fichier (à toucher seulement si le script se plaint de la lecture)
TEMPS_EN = "auto"                # unité de la 1re colonne : "auto", "s", "min" ou "ms"
FREQUENCE_HZ = None              # None = calculée automatiquement ; sinon par ex. 2000
APERCU_SEULEMENT = False         # True = affiche le signal avec une grille pour relever
                                 # les temps des phases, puis s'arrête

# nom : (type, début en s, fin en s)  -> FENÊTRES DE PHASES (vérifiées à la main avec APERCU_SEULEMENT = True)
PHASES = {
    "MVCi_1":                     ("mvc",      6.0,  13.0),
    "MVCi_2":                     ("mvc",     16.0,  22.5),
    "Explosives_initiales":       ("explosif", 22.5,  38.5),
    "Epuisement":                 ("fatigue", 38.5,  99.5),
    "MVC_post_epuisement":        ("mvc",    104.5, 112.0),
    "Explosives_post_epuisement": ("explosif", 112.5, 123.5),
    "MVC_post_pause":             ("mvc",    124.5, 131.5),
    "Explosives_post_pause":      ("explosif", 132.0, 144.0),
}

# Rôle de chaque phase (à adapter seulement si tu renommes les phases ci-dessus)
MVC_INITIALES = ["MVCi_1", "MVCi_2"]
MVC_POST_EPUISEMENT = "MVC_post_epuisement"
MVC_POST_PAUSE = "MVC_post_pause"
EXPLOSIVES = {
    "initial": "Explosives_initiales",
    "post_epuisement": "Explosives_post_epuisement",
    "post_pause": "Explosives_post_pause",
}
PHASE_FATIGUE = "Epuisement"

# Contractions explosives à exclure à la main après avoir regardé les zooms
# Exemple : EXCLURE = [("Explosives_post_epuisement", 1)]  (phase, numéro)
EXCLURE = []

# Détection
NB_EXPLOSIVES = 5                # nombre de contractions explosives par série
PROMINENCES_ESSAYEES = [0.40, 0.30, 0.20, 0.15]  # on assouplit jusqu'à trouver NB_EXPLOSIVES pics
FRACTION_ONSET = 0.05            # début de force = 5 % du pic au-dessus de la base
SEUILS_EMG_ECARTS_TYPES = (5, 3)  # début EMG = base + 5 écarts-types (puis 3 si rien trouvé)
DUREE_MIN_EMG_MS = 15            # l'EMG doit rester au-dessus du seuil 15 ms
TEMPS_AU_PIC_MAX_MS = 2000       # plafond large : au-delà, montée trop lente pour être "explosive"
                                 # (le temps au pic est mesuré et affiché dans tous les cas)
EMD_MIN_MS, EMD_MAX_MS = 10, 150 # EMD plausible (sinon : à vérifier)
FENETRE_FATIGUE_S = 5.0          # fenêtres d'analyse de l'épuisement
# ==================================================================

DOSSIER = f"resultats_{SUJET}_{CONDITION}"
os.makedirs(DOSSIER, exist_ok=True)

# ---------- 1. Chargement et filtrage ----------
def _est_nombre(x):
    try:
        float(x.replace(",", "."))
        return True
    except ValueError:
        return False


with open(FICHIER, encoding="utf-8-sig", errors="replace") as f:   # saute les lignes d'en-tête
    entete, ncol = 0, 0
    for ligne in f:
        mots = ligne.split()
        if len(mots) >= 3 and all(_est_nombre(m) for m in mots[:3]):
            ncol = min(len(mots), 5)
            break
        entete += 1
if ncol < 3:
    raise SystemExit("Il faut au moins 3 colonnes de nombres : temps, force, EMG brut. "
                     "Vérifie l'export du fichier.")
if entete:
    print(f"{entete} ligne(s) d'en-tête ignorée(s) au début du fichier")

df = pd.read_csv(
    FICHIER, sep=r"\s+", header=None, engine="python", dtype=str,
    names=["t", "force", "emg", "emg_abs", "emg_abs_lisse"][:ncol],
    usecols=range(ncol), skiprows=entete, encoding="utf-8-sig", encoding_errors="replace",
)
for c in df.columns:   # virgules décimales acceptées, lignes d'en-tête ignorées
    df[c] = pd.to_numeric(df[c].str.replace(",", ".", regex=False), errors="coerce")
df = df.dropna().reset_index(drop=True)

# --- Unité du temps et fréquence d'échantillonnage ---
t_brut = df["t"].to_numpy()
pas_moyen = (t_brut[-1] - t_brut[0]) / (len(t_brut) - 1)   # robuste si le temps est arrondi
FACTEURS = {"s": 1.0, "min": 60.0, "ms": 0.001}
if TEMPS_EN == "auto":
    unite = next((u for u, k in FACTEURS.items()
                  if 20 <= 1.0 / (pas_moyen * k) <= 50000), None)
    if unite is None:
        raise SystemExit("Impossible de deviner l'unité du temps (1re colonne). "
                         "Règle TEMPS_EN (\"s\", \"min\" ou \"ms\") et/ou FREQUENCE_HZ.")
else:
    unite = TEMPS_EN
fs = FREQUENCE_HZ or 1.0 / (pas_moyen * FACTEURS[unite])
if not FREQUENCE_HZ:   # on arrondit aux fréquences usuelles (écart < 2 %)
    usuelles = [100, 200, 250, 500, 1000, 2000, 2500, 5000, 10000, 20000]
    proche = min(usuelles, key=lambda f: abs(f - fs))
    if abs(proche - fs) / proche < 0.02:
        fs = float(proche)
t = np.arange(len(t_brut)) / fs   # axe du temps reconstruit (s), sans erreur d'arrondi
print(f"Temps lu en : {unite} | fréquence d'échantillonnage : {fs:.0f} Hz "
      f"| durée : {t[-1]:.1f} s ({len(t)} points)")

nyq = fs / 2
b_bp, a_bp = butter(4, [20 / nyq, 450 / nyq], btype="band")
emg = filtfilt(b_bp, a_bp, df["emg"].to_numpy())
b_n, a_n = iirnotch(50, 30, fs)                 # secteur 50 Hz
emg = filtfilt(b_n, a_n, emg)

b_lp, a_lp = butter(4, 50 / nyq, btype="low")
force = filtfilt(b_lp, a_lp, df["force"].to_numpy())

n_rms = int(0.010 * fs)
env = np.sqrt(np.convolve(emg**2, np.ones(n_rms) / n_rms, mode="same"))

if APERCU_SEULEMENT:
    fig_a, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(14, 7))
    ax1.plot(t, force, color="tab:red", lw=0.8)
    ax2.plot(t, env, color="tab:blue", lw=0.8)
    ax1.set_ylabel("Force (kg)")
    ax2.set_ylabel("Enveloppe EMG (mV)")
    ax2.set_xlabel("Temps (s)")
    for ax in (ax1, ax2):
        ax.xaxis.set_minor_locator(AutoMinorLocator(5))
        ax.grid(True, which="major", alpha=0.5)
        ax.grid(True, which="minor", alpha=0.2)
    ax2.set_xlim(0, t[-1])
    plt.tight_layout()
    print("Aperçu seulement : relève les temps de début et de fin de chaque phase, "
          "recopie-les dans PHASES, puis remets APERCU_SEULEMENT = False.")
    plt.show()
    raise SystemExit


# ---------- 2. Fonctions utilitaires ----------
def idx(secondes):
    return int(round(secondes * fs))


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x) ** 2)))


def mdf(x):
    """Fréquence médiane (Hz) de l'EMG, entre 20 et 450 Hz (méthode de Welch)."""
    nper = min(len(x), int(0.25 * fs))
    f, p = welch(x, fs, nperseg=nper, noverlap=nper // 2)
    m = (f >= 20) & (f <= 450)
    c = np.cumsum(p[m])
    return float(f[m][np.searchsorted(c, c[-1] / 2)])


def div(a, b):
    return np.nan if (np.isnan(a) or np.isnan(b) or b == 0) else a / b


def premier_depassement(debut, fin, seuil, duree_ms):
    """Premier instant où l'enveloppe EMG reste au-dessus du seuil assez longtemps."""
    n = max(1, int(duree_ms / 1000 * fs))
    debut = max(0, debut)
    au_dessus = (env[debut:fin] > seuil).astype(int)
    if len(au_dessus) < n:
        return None
    run = np.convolve(au_dessus, np.ones(n, dtype=int), mode="valid")
    ok = np.where(run >= n)[0]
    return debut + int(ok[0]) if len(ok) else None


fin_max = max(f for _, _, f in PHASES.values())
if fin_max > t[-1] + 0.5:
    raise SystemExit(
        f"\nLes phases de PHASES vont jusqu'à {fin_max:.0f} s, mais l'enregistrement ne dure "
        f"que {t[-1]:.1f} s.\nSoit l'unité du temps est mal lue (essaie TEMPS_EN = \"min\" ou "
        f"\"ms\"), soit les fenêtres de PHASES ne correspondent pas à ce test :\n"
        f"mets APERCU_SEULEMENT = True pour relever les bons temps.")

# ---------- 3. Analyse des phases ----------
def analyser_mvc(nom, a, b):
    n = int(0.5 * fs)
    moy = np.convolve(force[a:b], np.ones(n) / n, mode="valid")
    i0 = int(np.argmax(moy))
    deb, fin = a + i0, a + i0 + n
    pic = float(moy[i0])
    r = rms(emg[deb:fin])
    return {
        "phase": nom, "type": "MVC", "numero": 1,
        "pic_force_kg": pic,
        "t_pic_s": t[deb + n // 2],
        "RMS_EMG_mV": r,
        "MDF_Hz": mdf(emg[deb:fin]),
        "rapport_force_EMG": div(pic, r),
        "_i0": deb, "_i1": fin,
    }


def trouver_pics(a, b):
    """Repère les pics des contractions explosives dans [a, b[.
    On part d'une prominence stricte et on l'assouplit jusqu'à trouver NB_EXPLOSIVES pics ;
    s'il y en a trop, on garde les NB_EXPLOSIVES les plus marqués."""
    seg = force[a:b]
    amplitude = seg.max() - seg.min()
    pics, prom, frac = np.array([], dtype=int), np.array([]), PROMINENCES_ESSAYEES[0]
    for frac in PROMINENCES_ESSAYEES:
        pics, props = find_peaks(seg, prominence=frac * amplitude, distance=idx(1.0))
        prom = props["prominences"]
        if len(pics) >= NB_EXPLOSIVES:
            break
    if len(pics) > NB_EXPLOSIVES:
        garder = np.sort(np.argsort(prom)[-NB_EXPLOSIVES:])
        pics = pics[garder]
    return a + pics, frac


def analyser_explosives(nom, a, b):
    lignes = []
    pics, frac = trouver_pics(a, b)
    print(f"{nom} : {len(pics)} contractions explosives détectées "
          f"(attendu : {NB_EXPLOSIVES}, prominence retenue : {frac:.0%} de l'amplitude)")
    if len(pics) != NB_EXPLOSIVES:
        print("   -> vérifie les fenêtres de PHASES et la vue générale")
    precedent = None
    for k, ip in enumerate(pics, start=1):
        # Le pied de la montée se cherche depuis la contraction précédente
        # (ou 1 s avant le début de la phase), 5 s au maximum avant le pic.
        debut = max(0, a - idx(1.0)) if precedent is None else precedent
        debut = max(debut, ip - idx(5.0))
        # Creux avant la montée : minimum de la force lissée sur 100 ms (un lissage évite de
        # prendre pour du repos un creux artificiel juste après le relâchement d'une MVC)
        n_lis = idx(0.1)
        lisse = np.convolve(force[debut:ip], np.ones(n_lis) / n_lis, mode="valid")
        if len(lisse):
            iv = debut + int(np.argmin(lisse)) + n_lis // 2
        else:
            iv = debut + int(np.argmin(force[debut:ip]))
        nb = idx(0.05)
        base = float(np.mean(force[max(0, iv - nb): iv + nb + 1]))
        pic = float(force[ip])
        seuil = base + FRACTION_ONSET * (pic - base)
        sous = np.where(force[iv:ip] < seuil)[0]
        i_force = iv + (int(sous[-1]) if len(sous) else 0)
        precedent = ip

        # Début de l'activation EMG (seuil strict, puis assoupli si rien trouvé)
        i_emg, seuil_utilise = None, None
        a0, a1 = i_force - idx(0.6), i_force - idx(0.3)
        if a0 >= 0:
            mu, sd = env[a0:a1].mean(), env[a0:a1].std()
            for kk in SEUILS_EMG_ECARTS_TYPES:
                i_emg = premier_depassement(
                    i_force - idx(0.3), i_force + idx(0.05),
                    mu + kk * sd, DUREE_MIN_EMG_MS)
                if i_emg is not None:
                    seuil_utilise = kk
                    break

        def force_a(ms):
            return force[min(i_force + idx(ms / 1000), len(t) - 1)] - base

        temps_pic = (t[ip] - t[i_force]) * 1000
        emd_brut = (t[i_force] - t[i_emg]) * 1000 if i_emg is not None else np.nan

        raisons, exclue = [], False
        if (nom, k) in EXCLURE:
            raisons.append("exclue manuellement")
            exclue = True
        if temps_pic > TEMPS_AU_PIC_MAX_MS:
            raisons.append(f"montée très lente (> {TEMPS_AU_PIC_MAX_MS} ms)")
            exclue = True
        emd_ok = False
        if i_emg is None:
            raisons.append("début EMG non détecté")
        elif not (EMD_MIN_MS <= emd_brut <= EMD_MAX_MS):
            raisons.append("EMD hors plage")
        else:
            emd_ok = True
            if seuil_utilise != SEUILS_EMG_ECARTS_TYPES[0]:
                raisons.append(f"EMG détecté avec un seuil assoupli ({seuil_utilise} écarts-types)")

        lignes.append({
            "phase": nom, "type": "explosif", "numero": k,
            "pic_force_kg": pic - base,
            "t_debut_force_s": t[i_force],
            "temps_au_pic_ms": temps_pic,
            "RFD_0_50_kg_s": force_a(50) / 0.050,
            "RFD_0_100_kg_s": force_a(100) / 0.100,
            "RFD_0_200_kg_s": force_a(200) / 0.200,
            "RMS_EMG_0_100ms_mV": rms(emg[i_force:i_force + idx(0.1)]),
            "EMD_brut_ms": emd_brut,
            "EMD_ms": emd_brut if (emd_ok and not exclue) else np.nan,
            "exclue": exclue,
            "a_verifier": "; ".join(raisons),
            "_i_force": i_force,
            "_i_emg": np.nan if i_emg is None else i_emg,
            "_i_pic": ip,
        })

    # Un pic très inférieur aux autres n'est probablement pas une vraie explosive
    if len(lignes) >= 3:
        med = float(np.median([l["pic_force_kg"] for l in lignes]))
        for l in lignes:
            if l["pic_force_kg"] < 0.5 * med:
                l["a_verifier"] = "; ".join(filter(None, [l["a_verifier"],
                                            "pic < 50 % de la médiane de la phase"]))
    return lignes


def analyser_fatigue(nom, a, b):
    lignes = []
    pas = idx(FENETRE_FATIGUE_S)
    for k, d in enumerate(range(a, b - pas + 1, pas), start=1):
        f_moy = float(force[d:d + pas].mean())
        r = rms(emg[d:d + pas])
        lignes.append({
            "phase": nom, "fenetre": k,
            "t_milieu_s": t[d + pas // 2],
            "force_moyenne_kg": f_moy,
            "RMS_EMG_mV": r,
            "MDF_Hz": mdf(emg[d:d + pas]),
            "rapport_force_EMG": div(f_moy, r),
        })
    return lignes


mvc_l, expl_l, fat_l = [], [], []
for nom, (type_, debut, fin) in PHASES.items():
    a, b = idx(debut), min(idx(fin), len(t) - 1)
    if type_ == "mvc":
        mvc_l.append(analyser_mvc(nom, a, b))
    elif type_ == "explosif":
        expl_l += analyser_explosives(nom, a, b)
    elif type_ == "fatigue":
        fat_l += analyser_fatigue(nom, a, b)

mvc = pd.DataFrame(mvc_l)
expl = pd.DataFrame(expl_l)
fat = pd.DataFrame(fat_l)

# ---------- 4. Résumés ----------
VARS_EXPL = ["pic_force_kg", "temps_au_pic_ms", "RFD_0_50_kg_s", "RFD_0_100_kg_s",
             "RFD_0_200_kg_s", "RMS_EMG_0_100ms_mV", "EMD_ms"]

resume_expl = pd.DataFrame()
if len(expl):
    ok = expl[~expl["exclue"]]
    g = ok.groupby("phase", sort=False)[VARS_EXPL].agg(["mean", "std", "count"])
    g.columns = [f"{v}_{s}" for v, s in g.columns]
    g["pic_force_CV_%"] = g["pic_force_kg_std"] / g["pic_force_kg_mean"] * 100
    g["n_retenues"] = ok.groupby("phase", sort=False).size()
    resume_expl = g.reset_index()


def val_mvc(noms, var):
    return float(mvc.loc[mvc["phase"].isin(noms), var].mean())


def val_expl(phase, var):
    if resume_expl.empty or phase not in set(resume_expl["phase"]):
        return np.nan
    return float(resume_expl.set_index("phase").loc[phase, f"{var}_mean"])


def ligne_indic(nom, ini, pe, pp):
    var_ep = div(pe - ini, ini) * 100
    recup = div(pp - pe, ini - pe) * 100
    remarque = ""
    if not np.isnan(var_ep) and abs(var_ep) < 5:
        remarque = "variation < 5 % après épuisement : % de récupération peu fiable"
    return {
        "indicateur": nom, "initial": ini, "post_epuisement": pe, "post_pause": pp,
        "variation_epuisement_%": var_ep,
        "part_perte_recuperee_%": recup,
        "retour_au_initial_%": div(pp, ini) * 100,
        "remarque": remarque,
    }


indic = []
for var in ["pic_force_kg", "RMS_EMG_mV", "MDF_Hz", "rapport_force_EMG"]:
    indic.append(ligne_indic(
        f"MVC_{var}",
        val_mvc(MVC_INITIALES, var),
        val_mvc([MVC_POST_EPUISEMENT], var),
        val_mvc([MVC_POST_PAUSE], var)))
for var in VARS_EXPL:
    indic.append(ligne_indic(
        f"explosif_{var}",
        val_expl(EXPLOSIVES["initial"], var),
        val_expl(EXPLOSIVES["post_epuisement"], var),
        val_expl(EXPLOSIVES["post_pause"], var)))
indic = pd.DataFrame(indic)

# Fiabilité des deux MVC initiales
m = mvc[mvc["phase"].isin(MVC_INITIALES)]["pic_force_kg"].to_numpy()
fiab = pd.DataFrame([{
    "MVCi_1_kg": m[0] if len(m) > 0 else np.nan,
    "MVCi_2_kg": m[1] if len(m) > 1 else np.nan,
    "ecart_entre_les_deux_%": (abs(m[0] - m[1]) / m.mean() * 100) if len(m) > 1 else np.nan,
}])

# Épuisement
fat_resume = pd.DataFrame()
if len(fat) >= 3:
    x = fat["t_milieu_s"]
    fat_resume = pd.DataFrame([{
        "duree_analysee_s": float(len(fat) * FENETRE_FATIGUE_S),
        "force_debut_kg": fat["force_moyenne_kg"].iloc[0],
        "force_fin_kg": fat["force_moyenne_kg"].iloc[-1],
        "variation_force_%": div(fat["force_moyenne_kg"].iloc[-1] - fat["force_moyenne_kg"].iloc[0],
                                 fat["force_moyenne_kg"].iloc[0]) * 100,
        "pente_force_kg_s": linregress(x, fat["force_moyenne_kg"]).slope,
        "RMS_debut_mV": fat["RMS_EMG_mV"].iloc[0],
        "RMS_fin_mV": fat["RMS_EMG_mV"].iloc[-1],
        "pente_RMS_mV_s": linregress(x, fat["RMS_EMG_mV"]).slope,
        "MDF_debut_Hz": fat["MDF_Hz"].iloc[0],
        "MDF_fin_Hz": fat["MDF_Hz"].iloc[-1],
        "pente_MDF_Hz_s": linregress(x, fat["MDF_Hz"]).slope,
    }])


# ---------- 5. Sauvegarde des tableaux ----------
def publie(d):
    d = d[[c for c in d.columns if not c.startswith("_")]].copy()
    d.insert(0, "sujet", SUJET)
    d.insert(1, "condition", CONDITION)
    return d


feuilles = {
    "MVC": mvc,
    "Explosives": expl,
    "Resume_explosives": resume_expl,
    "Recuperation": indic,
    "Fiabilite_MVCi": fiab,
    "Fatigue_fenetres": fat,
    "Fatigue_resume": fat_resume,
}
for nom, d in feuilles.items():
    if len(d):
        publie(d).to_csv(os.path.join(DOSSIER, f"{nom}.csv"),
                         index=False, sep=";", decimal=",")
try:
    with pd.ExcelWriter(os.path.join(DOSSIER, f"resultats_{SUJET}_{CONDITION}.xlsx")) as w:
        for nom, d in feuilles.items():
            if len(d):
                publie(d).to_excel(w, sheet_name=nom[:31], index=False)
except ImportError:
    print("(Pour avoir aussi un fichier Excel : pip install openpyxl)")

# ---------- 6. Affichage console ----------
print("\n=== MVC ===")
print(publie(mvc).drop(columns=["sujet", "condition"]).round(3).to_string(index=False))
print("\n=== Fiabilité des MVC initiales ===")
print(fiab.round(2).to_string(index=False))
if len(expl):
    print("\n=== Contractions explosives : détail ===")
    print(expl[["phase", "numero", "pic_force_kg", "temps_au_pic_ms", "EMD_brut_ms",
                "exclue", "a_verifier"]].round(1).to_string(index=False))
    print("\n=== Résumé des contractions explosives (hors exclues) ===")
    print(resume_expl.round(2).to_string(index=False))
    douteuses = expl[expl["a_verifier"] != ""]
    if len(douteuses):
        print("\n=== Contractions à vérifier sur les zooms ===")
        print(douteuses[["phase", "numero", "a_verifier"]].to_string(index=False))
print("\n=== Indicateurs de récupération ===")
print(indic.round(2).to_string(index=False))
if len(fat_resume):
    print("\n=== Épuisement ===")
    print(fat_resume.round(3).T.to_string(header=False))


# ---------- 7. Figures ----------
def sauver_fig(fig, nom):
    fig.tight_layout()
    fig.savefig(os.path.join(DOSSIER, nom), dpi=130)


# 7a. Vue générale
couleurs = {"mvc": "#f4a261", "explosif": "#2a9d8f", "fatigue": "#e9c46a"}
fig_g, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(13, 7))
ax1.plot(t, force, color="tab:red", lw=0.8)
ax2.plot(t, env, color="tab:blue", lw=0.8)
for nom, (type_, debut, fin) in PHASES.items():
    for ax in (ax1, ax2):
        ax.axvspan(debut, fin, color=couleurs[type_], alpha=0.25)
    ax1.text((debut + fin) / 2, 0.98, nom, rotation=90, va="top", ha="center",
             fontsize=7, transform=ax1.get_xaxis_transform())
for _, r in expl.iterrows():
    i_f = int(r["_i_force"])
    if r["exclue"]:
        ax1.plot(t[i_f], force[i_f], "kx", ms=8)
    else:
        ax1.plot(t[i_f], force[i_f], "ro")
        if pd.notna(r["_i_emg"]) and r["EMD_ms"] == r["EMD_ms"]:
            ax2.plot(t[int(r["_i_emg"])], env[int(r["_i_emg"])], "go")
ax1.set_ylabel("Force (kg)")
ax2.set_ylabel("Enveloppe EMG (mV)")
ax2.set_xlabel("Temps (s)")
ax2.set_xlim(0, t[-1])
sauver_fig(fig_g, "00_vue_generale.png")

# 7b. Fenêtres d'analyse des MVC
if len(mvc):
    fig, axes = plt.subplots(1, len(mvc), figsize=(4.2 * len(mvc), 3.8), squeeze=False)
    for ax, (_, r) in zip(axes[0], mvc.iterrows()):
        lo, hi = idx(PHASES[r["phase"]][1]), min(idx(PHASES[r["phase"]][2]), len(t) - 1)
        ax.plot(t[lo:hi], force[lo:hi], color="tab:red", lw=1)
        ax.axvspan(t[int(r["_i0"])], t[int(r["_i1"])], color="gold", alpha=0.5)
        ax_e = ax.twinx()
        ax_e.plot(t[lo:hi], env[lo:hi], color="tab:blue", lw=0.5, alpha=0.5)
        ax.set_title(f"{r['phase']}\n{r['pic_force_kg']:.2f} kg | MDF {r['MDF_Hz']:.0f} Hz",
                     fontsize=9)
        ax.set_xlabel("Temps (s)")
    axes[0][0].set_ylabel("Force (kg)")
    sauver_fig(fig, "01_MVC_fenetres_analyse.png")
    plt.close(fig)

# 7c. Zoom sur chaque contraction explosive (±0,5 s)
for nom in expl["phase"].unique() if len(expl) else []:
    sous = expl[expl["phase"] == nom]
    n = len(sous)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.8), squeeze=False)
    for ax, (_, r) in zip(axes[0], sous.iterrows()):
        i0 = int(r["_i_force"])
        lo, hi = max(0, i0 - idx(0.5)), min(len(t) - 1, i0 + idx(1.0))
        x = (t[lo:hi] - t[i0]) * 1000
        ax.plot(x, force[lo:hi], color="tab:red", lw=1)
        ax.axvline(0, color="red", ls="--", lw=1)
        ax_e = ax.twinx()
        ax_e.plot(x, env[lo:hi], color="tab:blue", lw=0.7, alpha=0.7)
        if pd.notna(r["_i_emg"]):
            ax.axvline((t[int(r["_i_emg"])] - t[i0]) * 1000, color="green", ls="--", lw=1)
        ip = int(r["_i_pic"])
        ax.plot((t[ip] - t[i0]) * 1000, force[ip], "rv", ms=6)
        emd_txt = "EMD ?" if np.isnan(r["EMD_brut_ms"]) else f"EMD {r['EMD_brut_ms']:.0f} ms"
        ax.set_title(f"#{int(r['numero'])}  {emd_txt} | pic à {r['temps_au_pic_ms']:.0f} ms",
                     fontsize=9,
                     color="darkorange" if r["a_verifier"] else "black")
        ax.set_xlabel("ms (0 = début de la force)")
    axes[0][0].set_ylabel("Force (kg)")
    fig.suptitle(f"{nom}  (rouge : début force, vert : début EMG, triangle : pic)", fontsize=10)
    sauver_fig(fig, f"zoom_{nom}.png")
    plt.close(fig)

# 7d. Épuisement
if len(fat) >= 3:
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 8))
    for ax, (col, lab, c) in zip(axes, [
            ("force_moyenne_kg", "Force (kg)", "tab:red"),
            ("RMS_EMG_mV", "RMS EMG (mV)", "tab:blue"),
            ("MDF_Hz", "MDF (Hz)", "tab:green")]):
        ax.plot(fat["t_milieu_s"], fat[col], "o-", color=c)
        ax.set_ylabel(lab)
    lr = linregress(fat["t_milieu_s"], fat["MDF_Hz"])
    xs = fat["t_milieu_s"].to_numpy()
    axes[2].plot(xs, lr.intercept + lr.slope * xs, "k--",
                 label=f"pente = {lr.slope:.3f} Hz/s")
    axes[2].legend()
    axes[2].set_xlabel("Temps (s)")
    sauver_fig(fig, "02_epuisement.png")
    plt.close(fig)

print(f"\nTout est enregistré dans le dossier : {DOSSIER}")
plt.show()
