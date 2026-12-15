"""
Lance toute la chaîne sur 6 sujets FICTIFS (3 actifs, 3 passifs) pour vérifier que le code tourne.
Utilisation (depuis la racine du dépôt) :  python demo/run_demo.py
Les résultats sont écrits dans demo/sortie_demo/ (ignoré par git).
Aucune donnée réelle n'est utilisée : les signaux sont simulés par make_demo_signal.py.
"""
import os, re, subprocess, sys, pathlib

RACINE = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS, SORTIE = RACINE / "scripts", RACINE / "demo" / "sortie_demo"
SORTIE.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, MPLBACKEND="Agg")          # pas de fenêtres de figures

sujets = [("S01", "active"), ("S02", "active"), ("S03", "active"),
          ("S04", "passive"), ("S05", "passive"), ("S06", "passive")]

def lancer(args):
    r = subprocess.run([sys.executable, *map(str, args)], cwd=SORTIE, env=env, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"Échec : {args}\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")

def script_regle(nom, s, cond, fichier):
    """Copie du script avec FICHIER / SUJET / CONDITION réglés (les scripts originaux ne sont pas modifiés)."""
    txt = (SCRIPTS / nom).read_text(encoding="utf-8")
    for var, val in [("FICHIER", fichier), ("SUJET", s), ("CONDITION", cond)]:
        txt, n = re.subn(rf'^{var} = ".*?"', f'{var} = "{val}"', txt, count=1, flags=re.M)
        assert n == 1, (nom, var)
    out = SORTIE / f"_tmp_{nom}"
    out.write_text(txt, encoding="utf-8")
    return out

for i, (s, cond) in enumerate(sujets, start=1):
    sig = f"signal_{s}.txt"
    lancer([RACINE / "demo" / "make_demo_signal.py", sig, i])
    for nom in ("analyse_complete_v2.py", "mdf_epuisement_biopac.py"):
        lancer([script_regle(nom, s, cond, sig)])
    print(f"{s} ({cond}) : analyse par sujet OK")

# métadonnées fictives
(SORTIE / "sujets.csv").write_text(
    "sujet;sexe;age\nS01;F;22\nS02;M;23\nS03;F;21\nS04;M;22\nS05;F;24\nS06;M;21\n", encoding="utf-8")
lancer([SCRIPTS / "analyse_groupes.py", "."]);  print("analyse des groupes OK")
lancer([SCRIPTS / "complements.py", "."]);      print("compléments OK")
for f in SORTIE.glob("_tmp_*.py"): f.unlink()
print(f"\nTerminé. Résultats fictifs dans {SORTIE}")
