"""
ANALYSE DE LA MDF PENDANT L'ÉPUISEMENT (Biopac Student Lab, export texte)

Reprend le chargement et le filtrage de analyse_complete_v2.py, mais se concentre
sur la période d'épuisement :
  - fenêtres glissantes (durée et recouvrement réglables)
  - MDF avec interpolation (pas de grille de 4 Hz), MNF, RMS, force moyenne
  - pente, variation relative, R² et p-value de la tendance
  - figure + CSV (+ Excel si openpyxl est installé)

Installation : pip install -r requirements.txt  (voir le README)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, iirnotch, welch
from scipy.stats import linregress

# ============================ RÉGLAGES ============================
FICHIER = "mon_fichier.txt"       # <-- nom exact du fichier .txt exporté de Biopac
SUJET = ""                 # <-- CODE ANONYME du sujet (ex. "S01"), jamais le nom réel
CONDITION = ""             # "passive" ou "active"

# Ordre des colonnes du fichier exporté (t = temps). Par défaut : temps, force, EMG.
# Si l'export est dans l'ordre force, temps, EMG, mettre ["force", "t", "emg"].
# (analyse_complete_v2.py suppose ["t", "force", "emg"])
ORDRE_COLONNES = ["t", "force", "emg"]

TEMPS_EN = "auto"                 # "auto", "s", "min" ou "ms"
FREQUENCE_HZ = None               # None = calculée automatiquement

# Période d'épuisement (mêmes valeurs que "Epuisement" dans PHASES de analyse_complete_v2.py)
T_DEBUT = 38.5
T_FIN = 99.5

# Fenêtres d'analyse
FENETRE_S = 5.0                   # durée d'une fenêtre
RECOUVREMENT = 0.5                # 0 = fenêtres côte à côte, 0.5 = 50 % de recouvrement
SEGMENT_WELCH_S = 0.5             # segments de Welch -> résolution = 1 / 0,5 = 2 Hz
BANDE_HZ = (20, 450)
# ==================================================================

DOSSIER = f"resultats_{SUJET}_{CONDITION}"
os.makedirs(DOSSIER, exist_ok=True)


# ---------- 1. Chargement (même logique que analyse_complete_v2.py) ----------
def _est_nombre(x):
    try:
        float(x.replace(",", "."))
        return True
    except ValueError:
        return False


with open(FICHIER, encoding="utf-8-sig", errors="replace") as f:
    entete, ncol = 0, 0
    for ligne in f:
        mots = ligne.split()
        if len(mots) >= 3 and all(_est_nombre(m) for m in mots[:3]):
            ncol = min(len(mots), 5)
            break
        entete += 1
if ncol < 3:
    raise SystemExit("Il faut au moins 3 colonnes de nombres. Vérifie l'export du fichier.")

noms_col = (ORDRE_COLONNES + ["extra1", "extra2"])[:ncol]
df = pd.read_csv(
    FICHIER, sep=r"\s+", header=None, engine="python", dtype=str,
    names=noms_col, usecols=range(ncol), skiprows=entete,
    encoding="utf-8-sig", encoding_errors="replace",
)
for c in df.columns:
    df[c] = pd.to_numeric(df[c].str.replace(",", ".", regex=False), errors="coerce")
df = df.dropna().reset_index(drop=True)

t_brut = df["t"].to_numpy()
pas_moyen = (t_brut[-1] - t_brut[0]) / (len(t_brut) - 1)
FACTEURS = {"s": 1.0, "min": 60.0, "ms": 0.001}
if TEMPS_EN == "auto":
    unite = next((u for u, k in FACTEURS.items()
                  if 20 <= 1.0 / (pas_moyen * k) <= 50000), None)
    if unite is None:
        raise SystemExit("Unité du temps introuvable : règle TEMPS_EN et/ou FREQUENCE_HZ, "
                         "ou vérifie ORDRE_COLONNES.")
else:
    unite = TEMPS_EN
fs = FREQUENCE_HZ or 1.0 / (pas_moyen * FACTEURS[unite])
if not FREQUENCE_HZ:
    usuelles = [100, 200, 250, 500, 1000, 2000, 2500, 5000, 10000, 20000]
    proche = min(usuelles, key=lambda f: abs(f - fs))
    if abs(proche - fs) / proche < 0.02:
        fs = float(proche)
t = np.arange(len(t_brut)) / fs
print(f"Temps lu en : {unite} | fs = {fs:.0f} Hz | durée : {t[-1]:.1f} s")

if fs < 2.2 * BANDE_HZ[1]:
    print(f"Attention : fs = {fs:.0f} Hz est un peu juste pour une bande jusqu'à "
          f"{BANDE_HZ[1]} Hz (Nyquist = {fs / 2:.0f} Hz).")

# ---------- 2. Filtrage ----------
nyq = fs / 2
haut = min(BANDE_HZ[1], 0.95 * nyq)
b_bp, a_bp = butter(4, [BANDE_HZ[0] / nyq, haut / nyq], btype="band")
emg = filtfilt(b_bp, a_bp, df["emg"].to_numpy())
b_n, a_n = iirnotch(50, 30, fs)
emg = filtfilt(b_n, a_n, emg)

b_lp, a_lp = butter(4, 50 / nyq, btype="low")
force = filtfilt(b_lp, a_lp, df["force"].to_numpy())

if T_FIN > t[-1] + 0.5:
    raise SystemExit(f"T_FIN = {T_FIN} s dépasse la durée de l'enregistrement ({t[-1]:.1f} s). "
                     f"Vérifie TEMPS_EN et ORDRE_COLONNES.")


# ---------- 3. Indicateurs spectraux ----------
def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x) ** 2)))


def indices_spectraux(x):
    """MDF interpolée, MNF, et MDF 'méthode initiale' (point de grille) pour comparaison."""
    nper = min(len(x), int(SEGMENT_WELCH_S * fs))
    f, p = welch(x, fs, nperseg=nper, noverlap=nper // 2)
    m = (f >= BANDE_HZ[0]) & (f <= BANDE_HZ[1])
    f, p = f[m], p[m]
    c = np.cumsum(p)
    mdf_interp = float(np.interp(c[-1] / 2, c, f))
    mnf = float(np.sum(f * p) / np.sum(p))

    # méthode de analyse_complete_v2.py (segments de 0,25 s, sans interpolation), pour comparaison
    n0 = min(len(x), int(0.25 * fs))
    f0, p0 = welch(x, fs, nperseg=n0, noverlap=n0 // 2)
    m0 = (f0 >= 20) & (f0 <= 450)
    c0 = np.cumsum(p0[m0])
    mdf_ancienne = float(f0[m0][np.searchsorted(c0, c0[-1] / 2)])
    return mdf_interp, mnf, mdf_ancienne


# ---------- 4. Fenêtres glissantes sur l'épuisement ----------
a, b = int(round(T_DEBUT * fs)), min(int(round(T_FIN * fs)), len(t) - 1)
n_win = int(FENETRE_S * fs)
pas = max(1, int(n_win * (1 - RECOUVREMENT)))

lignes = []
for k, d in enumerate(range(a, b - n_win + 1, pas), start=1):
    seg_emg = emg[d:d + n_win]
    mdf_i, mnf, mdf_old = indices_spectraux(seg_emg)
    lignes.append({
        "fenetre": k,
        "t_debut_s": t[d],
        "t_milieu_s": t[d + n_win // 2],
        "force_moyenne_kg": float(force[d:d + n_win].mean()),
        "RMS_EMG_mV": rms(seg_emg),
        "MDF_Hz": mdf_i,
        "MNF_Hz": mnf,
        "MDF_methode_initiale_Hz": mdf_old,
    })
fat = pd.DataFrame(lignes)
if len(fat) < 3:
    raise SystemExit("Moins de 3 fenêtres : réduis FENETRE_S ou vérifie T_DEBUT / T_FIN.")

fat["MDF_relative_%"] = fat["MDF_Hz"] / fat["MDF_Hz"].iloc[0] * 100
print(f"{len(fat)} fenêtres de {FENETRE_S:g} s (recouvrement {RECOUVREMENT:.0%})")

# ---------- 5. Tendances ----------
resume = []
for col, unite_col in [("MDF_Hz", "Hz"), ("MNF_Hz", "Hz"),
                       ("RMS_EMG_mV", "mV"), ("force_moyenne_kg", "kg")]:
    lr = linregress(fat["t_milieu_s"], fat[col])
    x0, x1 = fat["t_milieu_s"].iloc[0], fat["t_milieu_s"].iloc[-1]
    debut = lr.intercept + lr.slope * x0
    fin = lr.intercept + lr.slope * x1
    resume.append({
        "indicateur": col,
        "valeur_debut_ajustee": debut,
        "valeur_fin_ajustee": fin,
        "variation_%": (fin - debut) / debut * 100 if debut else np.nan,
        "pente_par_s": lr.slope,
        "pente_pour_10s": lr.slope * 10,
        "R2": lr.rvalue ** 2,
        "p_value": lr.pvalue,
        "unite": unite_col,
    })
resume = pd.DataFrame(resume)

# NB : avec des fenêtres qui se recouvrent, les points ne sont pas indépendants,
# donc la p-value est trop optimiste. Pour une valeur plus prudente, mets RECOUVREMENT = 0.

# ---------- 6. Sauvegarde ----------
def publie(d):
    d = d.copy()
    d.insert(0, "sujet", SUJET)
    d.insert(1, "condition", CONDITION)
    return d


publie(fat).to_csv(os.path.join(DOSSIER, "MDF_epuisement_fenetres.csv"),
                   index=False, sep=";", decimal=",")
publie(resume).to_csv(os.path.join(DOSSIER, "MDF_epuisement_tendances.csv"),
                      index=False, sep=";", decimal=",")
try:
    with pd.ExcelWriter(os.path.join(DOSSIER, f"MDF_epuisement_{SUJET}_{CONDITION}.xlsx")) as w:
        publie(fat).to_excel(w, sheet_name="Fenetres", index=False)
        publie(resume).to_excel(w, sheet_name="Tendances", index=False)
except ImportError:
    print("(Pour avoir aussi un fichier Excel : pip install openpyxl)")

print("\n=== Fenêtres ===")
print(fat.round(2).to_string(index=False))
print("\n=== Tendances sur l'épuisement ===")
print(resume.round(4).to_string(index=False))

# ---------- 7. Figure ----------
fig, axes = plt.subplots(4, 1, sharex=True, figsize=(9, 10))
config = [
    ("force_moyenne_kg", "Force moyenne (kg)", "tab:red"),
    ("RMS_EMG_mV", "RMS EMG (mV)", "tab:blue"),
    ("MDF_Hz", "MDF (Hz)", "tab:green"),
    ("MNF_Hz", "MNF (Hz)", "tab:purple"),
]
x = fat["t_milieu_s"].to_numpy()
for ax, (col, lab, c) in zip(axes, config):
    ax.plot(x, fat[col], "o-", color=c, ms=4)
    lr = linregress(x, fat[col])
    ax.plot(x, lr.intercept + lr.slope * x, "k--", lw=1,
            label=f"pente = {lr.slope:.3g}/s  (R² = {lr.rvalue ** 2:.2f})")
    ax.set_ylabel(lab)
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
axes[-1].set_xlabel("Temps (s)")
fig.suptitle(f"Épuisement – {SUJET} ({CONDITION})")
fig.tight_layout()
fig.savefig(os.path.join(DOSSIER, "03_MDF_epuisement.png"), dpi=130)

print(f"\nTout est enregistré dans le dossier : {DOSSIER}")
plt.show()
