# rl-traffic-engineering-ac — Répartir le trafic avec des actions continues

Projet de Reinforcement Learning (sujet 8). Un agent **Acteur-Critique gaussien** (codé à la main en
PyTorch) décide quelle **part du trafic** de chaque paire source-destination envoyer sur chacun de ses
K = 3 chemins candidats, afin de minimiser l'**utilisation du lien le plus chargé** (MLU). Il est
comparé à des répartitions fixes (plus court chemin, ECMP, OSPF-InvCap), à des références par
optimisation (LP statique, LP(t−1), LP oracle par pas, heuristique gloutonne) et à SAC / TD3
(Stable-Baselines3).

- Rapport : [`report/rapport.md`](report/rapport.md)
- Rapport PDF (LaTeX) : [`report/rapport.pdf`](report/rapport.pdf), source [`report/rapport.tex`](report/rapport.tex)
- Hypothèses pré-enregistrées : commit `2a10fa2` (antérieur à la grille finale)

Tout tourne **sur un ordinateur portable, en CPU uniquement**.

## Installation

Prérequis : Python ≥ 3.10 et `make`.

```bash
git clone <url-du-depot> rl-traffic-engineering-ac
cd rl-traffic-engineering-ac
make install          # crée .venv et installe les versions épinglées (PyTorch CPU)
make test             # 57 tests, quelques secondes
```

`make install` exécute :
```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt   # torch==2.15.0+cpu depuis l'index CPU de PyTorch
.venv/bin/pip install -e . --no-deps
```

Sous Debian ou Ubuntu, si `python3 -m venv` échoue faute d'`ensurepip`, installez `python3-venv`.
Vous pouvez aussi utiliser `uv` :
`uv venv .venv && uv pip install --python .venv/bin/python --index-strategy unsafe-best-match -r requirements.txt -e .`

## Reproduire les résultats

| Commande | Ce qu'elle fait | Durée indicative (16 cœurs, 12 à 14 processus) |
|---|---|---|
| `make quick` | Pipeline réduit de bout en bout (toy6, AC et SAC, 2 seeds, 15 000 pas), sorties dans `results/quick/` | < 5 min |
| `make baselines` | Références et LP sur les scénarios de test et OOD figés | ≈ 1 min |
| `make hpsearch` | Petite recherche d'hyperparamètres (validation uniquement) | ≈ 5 min |
| `make train` | Grille principale (80 runs), ablations (30 runs), diagnostic post-hoc τ = 1 (20 runs) | ≈ 1 h 30 |
| `make eval` | Évaluation de tous les agents, test OOD, panne de lien | ≈ 10 min |
| `make figures` | Toutes les figures et tous les tableaux, à partir de `results/csv/` uniquement | ≈ 1 min |
| `make all` | Tout ce qui précède | ≈ 2 h |

Un run isolé est lancé ainsi :
```bash
.venv/bin/python scripts/train.py --algo ac  --topo abilene10 --form paths   --seed 0
.venv/bin/python scripts/train.py --algo sac --topo toy6      --form weights --seed 1
.venv/bin/python scripts/train.py --algo ac  --topo abilene10 --variant gamma0 --set agent.gamma=0
```
Durées mesurées par run (un cœur, 14 runs en parallèle, `results/tables/table_budget.md`) : AC ≈ 22 à
24 s (150 000 pas), AC-long ≈ 200 à 280 s (2 M pas), TD3 ≈ 14 à 16 min, SAC ≈ 24 à 30 min. Un run seul
sur une machine peu chargée est plus rapide.

Le nombre de processus se règle avec `make train JOBS=4`.

**Graines.** Les seeds d'entraînement sont 0 à 4 pour la grille principale et 100 et 101 pour la
recherche d'hyperparamètres. Les données ont des flux de seeds disjoints (`configs/traffic.yaml`) :
calibration 500, entraînement 1000, validation 2000, test 3000, OOD 4000. PyTorch tourne sur un seul
thread en mode déterministe. Chaque run écrit `runs/<expérience>/<run>/meta.json` (configuration
complète, seed, hash Git, versions, temps CPU et mur).

## Arborescence

```
configs/            topologies, trafic, environnement, agents, grilles d'expériences (YAML)
src/te_rl/
  topology.py       graphe orienté, capacités par sens
  paths.py          K chemins candidats (disjonction d'arcs), routes InvCap
  traffic.py        gravité, profil diurne, bruit AR(1), pics, calibration, scénarios figés
  problem.py        charges = Aᵀ(d ⊙ x) + fond ; actions → parts (softmax masqué / softmin)
  env.py            environnement vectorisé et environnement Gymnasium
  baselines.py      SP, ECMP-K, ECMP-min, InvCap, LP en deux étapes, glouton, flot multi-commodités
  metrics.py        MLU, débordement, temps de réaction, stabilité, Wilcoxon, Holm, bootstrap
  evaluate.py       évaluation commune (mêmes scénarios pour toutes les méthodes)
  robustness.py     panne de lien
  agents/           ac_gaussian.py (AC maison), sb3_runner.py (SAC/TD3/PPO), loading.py
scripts/            train, run_grid, collect_runs, evaluate, evaluate_failure, make_figures, run_all.sh
tests/              tests pytest
results/csv         résultats agrégés (versionnés)
results/tables      tableaux Markdown et CSV du rapport
results/figures     figures PNG (300 dpi) et PDF
report/             rapport (rapport.tex → rapport.pdf, version Markdown rapport.md)
```

## Résultats clés

Test avec pics, MLU moyenne (5 seeds, 30 jours par case). Détails et IC dans le rapport et
`results/tables/`.

| Charge 0,9 | `toy6` | `abilene10` |
|---|---|---|
| ECMP-K | 0,957 | 0,939 |
| LP-static | 0,455 | 0,489 |
| LP(t−1) | 0,421 | 0,465 |
| LP-oracle | 0,381 | 0,438 |
| **AC-parts** (AC maison, 150 000 pas) | 0,550 | 0,537 |
| AC-parts, 2 M pas | 0,500 | 0,478 |
| SAC-parts | 0,510 | 0,512 |

- **H1 soutenue** : l'AC maison réduit la MLU d'environ 42 % par rapport à l'ECMP-K, sur les deux
  topologies et aux charges 0,7, 0,9 et 1,1 (Wilcoxon + Holm, 5 seeds sur 5).
- **H2 non soutenue** : il reste derrière un LP statique (−10 % sur `abilene10`, −21 à −25 % sur `toy6`).
  La politique apprise est quasi statique : elle change peu son routage et réagit mal aux pics.
- SAC fait un peu mieux que l'AC à budget égal en pas, pour environ 70 fois plus de temps CPU. Aucun
  agent ne bat LP(t−1). La forme d'action par parts est préférable sur `abilene10`.

![Figure centrale](results/figures/central_mlu_vs_load.png)

