<div align="center">

# Répartir le trafic avec des actions continues

**Un Acteur-Critique gaussien pour l'ingénierie de trafic, comparé à l'ECMP, aux LP et à SAC / TD3**

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch CPU](https://img.shields.io/badge/PyTorch-2.15%20CPU-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-1.4-0081A5)](src/te_rl/env.py)
[![Tests](https://img.shields.io/badge/tests-57%20passing-2ea44f)](tests/)
[![Ruff](https://img.shields.io/badge/lint-ruff-D7FF64?logo=ruff&logoColor=black)](pyproject.toml)
[![Rapport](https://img.shields.io/badge/rapport-PDF-B31B1B?logo=latex&logoColor=white)](report/rapport.pdf)

[Rapport PDF](report/rapport.pdf) ·
[Démarrage rapide](#démarrage-rapide) ·
[Résultats](#résultats) ·
[Reproduire](#reproduire-les-résultats) ·
[Structure](#structure-du-dépôt)

<img src="results/figures/central_mlu_vs_load.png" alt="MLU et écart au LP oracle selon la charge" width="760">

</div>

---

## En bref

Un opérateur peut **répartir** le trafic de chaque paire source-destination sur plusieurs chemins.
Ce projet (sujet 8) entraîne un agent **Acteur-Critique gaussien, codé à la main en PyTorch**. Toutes
les 15 minutes, l'agent choisit la part du trafic envoyée sur chacun des K = 3 chemins candidats, pour
minimiser l'**utilisation du lien le plus chargé** (MLU).

- **Deux topologies** à capacités hétérogènes : `toy6` (6 nœuds) et `abilene10` (10 nœuds).
- **Un trafic réaliste** : modèle de gravité, profil diurne, bruit AR(1), pics soudains, 4 niveaux de
  charge et jeux de test hors distribution.
- **Deux formes d'action** : parts par chemin (softmax masqué) ou poids des liens (softmin, déployable
  en OSPF).
- **Huit références** sans apprentissage (SP, ECMP, OSPF-InvCap, LP statique, LP(t−1), LP oracle,
  glouton…) et **SAC / TD3** (Stable-Baselines3) à budget égal.
- **Un protocole statistique pré-enregistré** : 5 seeds, Wilcoxon apparié, correction de Holm, IC par
  bootstrap hiérarchique. Les hypothèses ont été figées au commit `2a10fa2`, avant la grille finale.
- **Tout tourne sur CPU**, sur un ordinateur portable.

## Résultats

MLU moyenne sur le test avec pics, charge 0,9 (5 seeds, 30 jours par case ; plus bas = mieux) :

| Méthode | `toy6` | `abilene10` |
|:---|:---:|:---:|
| ECMP-K (répartition égale) | 0,957 | 0,939 |
| LP statique (matrice moyenne) | 0,455 | 0,489 |
| LP(t−1) (réactif, un pas de retard) | 0,421 | 0,465 |
| LP oracle (borne inférieure) | 0,381 | 0,438 |
| **AC maison, parts** (150 000 pas) | **0,550** | **0,537** |
| AC maison, parts (2 M pas) | 0,500 | 0,478 |
| SAC, parts | 0,510 | 0,512 |

> [!NOTE]
> **H1 soutenue** : l'AC réduit la MLU d'environ **42 %** par rapport à l'ECMP-K, sur les deux
> topologies et aux charges 0,7, 0,9 et 1,1 (Wilcoxon + Holm, 5 seeds sur 5).
>
> **H2 non soutenue** : il reste 10 à 25 % derrière un LP statique. La politique apprise change peu
> son routage et réagit mal aux pics. SAC fait un peu mieux à budget égal en pas, pour environ 70 fois
> plus de temps CPU. Aucun agent ne bat LP(t−1).

Les détails (IC, métriques secondaires, ablations, OOD, panne de lien, cas d'échec) sont dans le
[rapport](report/rapport.pdf). Tous les tableaux sont générés dans [`results/tables/`](results/tables/).

<details>
<summary><b>Autres figures</b></summary>

| Parts apprises sur une paire touchée par un pic | Réaction aux pics |
|:---:|:---:|
| <img src="results/figures/splits_spike.png" width="400"> | <img src="results/figures/reaction_time.png" width="400"> |
| **Courbes d'apprentissage** | **Forme A (parts) contre forme B (poids)** |
| <img src="results/figures/learning_curves.png" width="400"> | <img src="results/figures/action_forms.png" width="400"> |

</details>

## Démarrage rapide

Prérequis : Python ≥ 3.10 et `make`.

```bash
git clone https://github.com/idrissziadi/rl-traffic-engineering-ac.git
cd rl-traffic-engineering-ac
make install   # crée .venv et installe les versions épinglées (PyTorch CPU)
make test      # 57 tests, quelques secondes
make quick     # pipeline réduit de bout en bout, moins de 5 min, sorties dans results/quick/
```

<details>
<summary>Installation manuelle, ou avec <code>uv</code></summary>

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt   # torch==2.15.0+cpu depuis l'index CPU de PyTorch
.venv/bin/pip install -e . --no-deps
```

Sous Debian ou Ubuntu, si `python3 -m venv` échoue faute d'`ensurepip`, installez `python3-venv`. Avec
`uv` :

```bash
uv venv .venv
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match -r requirements.txt -e .
```

</details>

## Reproduire les résultats

```mermaid
flowchart LR
    A[configs/*.yaml] --> B[make baselines<br/>références et LP]
    A --> C[make train<br/>130 runs]
    B --> D[make eval<br/>results/csv]
    C --> D
    D --> E[make figures<br/>tableaux et figures]
    E --> F[make report<br/>rapport.pdf]
```

| Commande | Ce qu'elle fait | Durée indicative¹ |
|:---|:---|:---:|
| `make quick` | Pipeline réduit (`toy6`, AC et SAC, 2 seeds, 15 000 pas) | < 5 min |
| `make baselines` | Références et LP sur les scénarios de test et OOD figés | ≈ 1 min |
| `make hpsearch` | Petite recherche d'hyperparamètres (validation uniquement) | ≈ 5 min |
| `make train` | Grille principale (80 runs), ablations (30), diagnostic post-hoc τ = 1 (20) | ≈ 1 h 30 |
| `make eval` | Évaluation de tous les agents, test OOD, panne de lien | ≈ 10 min |
| `make figures` | Figures et tableaux, **à partir de `results/csv/` uniquement** | ≈ 1 min |
| `make report` | Compile `report/rapport.tex` en PDF (pdflatex) | < 1 min |
| `make all` | Tout ce qui précède, sauf le rapport | ≈ 2 h |

¹ Sur 16 cœurs, avec 12 à 14 processus. Le nombre de processus se règle avec `make train JOBS=4`.

Lancer un run isolé :

```bash
.venv/bin/python scripts/train.py --algo ac  --topo abilene10 --form paths   --seed 0
.venv/bin/python scripts/train.py --algo sac --topo toy6      --form weights --seed 1
.venv/bin/python scripts/train.py --algo ac  --topo abilene10 --variant gamma0 --set agent.gamma=0
```

Durées mesurées par run, sur un cœur avec 14 runs en parallèle ([`table_budget.md`](results/tables/table_budget.md)) :

| AC (150 k pas) | AC-long (2 M pas) | TD3 (150 k pas) | SAC (150 k pas) |
|:---:|:---:|:---:|:---:|
| 22–24 s | 200–280 s | 14–16 min | 24–30 min |

<details>
<summary><b>Reproductibilité et seeds</b></summary>

- **Seeds d'entraînement** : 0 à 4 pour la grille principale, 100 et 101 pour la recherche
  d'hyperparamètres.
- **Flux de seeds disjoints pour les données** ([`configs/traffic.yaml`](configs/traffic.yaml)) :
  calibration 500, entraînement 1000, validation 2000, test 3000, OOD 4000.
- **Déterminisme** : PyTorch tourne sur un seul thread en mode déterministe.
- **Traçabilité** : chaque run écrit `runs/<expérience>/<run>/meta.json`, avec la configuration
  complète, la seed, le hash Git, les versions et les temps CPU et mur.

</details>

## Structure du dépôt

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
  agents/           ac_gaussian.py (AC maison), sb3_runner.py (SAC/TD3), loading.py
scripts/            train, run_grid, collect_runs, evaluate, evaluate_failure, make_figures, run_all.sh
tests/              tests pytest
results/            csv/ (résultats agrégés), tables/ (Markdown + CSV), figures/ (PNG 300 dpi + PDF)
report/             rapport.tex → rapport.pdf
```

## Équipe

Projet réalisé à l'École nationale Supérieure d'Informatique (ESI), en 3ᵉ année du cycle supérieur
(Master), par :

| Membre | Rôle |
|:---|:---|
| BOUKAKIOU Rayan | Environnement et données |
| HAMROUN Mouhamed Ali | Références et optimisation |
| HAMZA Omar | Acteur-Critique maison |
| LADOUL Mahdi | SAC / TD3 et expériences |
| SOUAYEB Oussama | Analyse et figures |
| ZIADI Idriss Yacine | Rédaction et reproductibilité |
