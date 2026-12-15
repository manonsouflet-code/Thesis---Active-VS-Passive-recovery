"""
Génère un enregistrement FICTIF (signal simulé, aucune donnée de participant)
au format d'export Biopac : temps (s) | force (kg) | EMG brut (mV), séparés par des espaces.
Les phases respectent les fenêtres par défaut de PHASES dans analyse_complete_v2.py.

Utilisation :  python demo/make_demo_signal.py demo/demo_signal.txt [graine]
Le signal n'a aucune valeur physiologique : il sert uniquement à vérifier que le code tourne.
"""
import sys
import numpy as np
from scipy.signal import butter, filtfilt

sortie = sys.argv[1] if len(sys.argv) > 1 else "demo_signal.txt"
graine = int(sys.argv[2]) if len(sys.argv) > 2 else 0
rng = np.random.default_rng(graine)
fs, duree = 1000, 145.0
t = np.arange(int(duree * fs)) / fs
force = np.zeros_like(t)
fatigue = np.zeros_like(t)          # 0 = repos, 1 = fatigue maximale (sert à décaler le spectre)

def mvc(a, b, pic):
    m = (t >= a + 1) & (t <= b - 0.5)
    force[m] = pic * np.minimum(1, (t[m] - a - 1) / 1.0) * (1 + 0.03 * np.sin(2 * np.pi * 0.5 * t[m]))

def explosives(starts, pic=8.0):
    for s in starts:
        m = t >= s
        x = t[m] - s
        force[m] += pic * np.where(x < 0.15, (x / 0.15) ** 2, np.exp(-(x - 0.15) / 0.3))

pic_mvc = rng.uniform(15, 25)
mvc(6, 13, pic_mvc); mvc(16, 22.5, pic_mvc * rng.uniform(0.95, 1.05))
explosives([25, 28, 31, 34, 37])
m = (t >= 38.5) & (t < 99.5)                       # épuisement : maintien qui décroît
force[m] = 0.6 * pic_mvc * (1 - 0.35 * (t[m] - 38.5) / 61)
fatigue[m] = (t[m] - 38.5) / 61
mvc(104.5, 112, pic_mvc * 0.75); explosives([114, 116, 118, 120, 122], 6.0)
mvc(124.5, 131.5, pic_mvc * 0.9); explosives([134, 136, 138, 140, 142], 7.0)
force += rng.normal(0, 0.02, len(t))

# EMG : bruit blanc dont l'amplitude suit la force et dont le spectre descend avec la fatigue
b1, a1 = butter(2, [30 / 500 * 1, 250 / 500], btype="band")
b2, a2 = butter(2, [30 / 500, 120 / 500], btype="band")
bruit = rng.normal(0, 1, len(t))
rapide, lent = filtfilt(b1, a1, bruit), filtfilt(b2, a2, bruit)
emg = (1 - fatigue) * rapide + fatigue * lent
emg *= 0.02 + 0.05 * np.clip(force, 0, None) / pic_mvc
# début EMG ~60 ms avant la force pour chaque explosive
emg = np.roll(emg, 0)
emg += rng.normal(0, 0.002, len(t))

np.savetxt(sortie, np.column_stack([t, force, emg]), fmt="%.5f", delimiter=" ",
           header="DONNEES FICTIVES - signal simule\ntemps force emg", comments="")
print(f"écrit : {sortie} ({len(t)} points, fs = {fs} Hz)")
