# Répartir le trafic avec des actions continues : un Acteur-Critique pour l'ingénierie de trafic

*Sujet 8 — Projet d'apprentissage par renforcement*
*Groupe : BOUKAKIOU Rayan, HAMROUN Mouhamed Ali, HAMZA Omar, LADOUL Mahdi, SOUAYEB Oussama,
ZIADI Idriss Yacine*

---

## 1. Problématique

### 1.1 Contexte
Un opérateur réseau ne choisit pas seulement *un* chemin par couple source-destination : il peut
**répartir** le trafic d'une même paire sur plusieurs chemins. C'est l'ingénierie de trafic (*traffic
engineering*, TE). L'objectif classique est de minimiser l'**utilisation du lien le plus chargé**
(MLU, *Maximum Link Utilization*). Une MLU basse laisse de la marge face aux pics et retarde la
congestion. Dans la pratique, on trouve trois grandes familles d'approches :

- **le routage statique**, par le plus court chemin ou l'ECMP (*Equal-Cost Multi-Path*, Hopps, 2000), qui
  coupe le trafic en parts égales ;
- **l'optimisation**, par programmation linéaire sur la matrice de trafic mesurée, ou par réglage des
  poids OSPF (Fortz & Thorup, 2000) ;
- **plus récemment, l'apprentissage par renforcement profond**, qui associe directement l'état du réseau
  à une configuration de routage (Valadarsky et al., 2017 ; Xu et al., 2018). Il sert aussi à accélérer
  ou décentraliser le TE à grande échelle (Teal, Xu et al., 2023 ; RedTE, Gui et al., 2024).

Les parts de trafic sont des **nombres réels**. Un agent qui les choisit a donc besoin d'un espace
d'actions continu, d'où une politique gaussienne de type **Acteur-Critique**.

### 1.2 Question et hypothèses testables
La question du sujet est : *un agent Acteur-Critique à actions continues peut-il mieux répartir le
trafic qu'une répartition fixe ?* Nous l'avons traduite en hypothèses chiffrées, **écrites et versionnées
avant les expériences finales** (`docs/hypothesis.md`) :

- **H1 (principale).** Sur nos deux topologies, dans les scénarios de test **avec pics** et pour des
  charges de **0,7, 0,9 et 1,1**, l'Acteur-Critique codé par le groupe (actions = parts par chemin)
  obtient une MLU moyenne **au moins 10 % plus basse que l'ECMP** (répartition égale sur les chemins
  candidats).
  - Test : Wilcoxon signé apparié, unilatéral, sur les 30 jours de test de chaque case, avec correction
    de Holm sur les 6 cases et α = 0,05.
  - Critère de robustesse annoncé à l'avance : chacune des 5 seeds doit faire mieux que l'ECMP.
  - **H0** : pas de réduction significative d'au moins 10 %.
- **H2 (secondaire).** Dans les mêmes cases, l'agent fait mieux qu'un **LP statique**, c'est-à-dire la
  répartition optimale pour la matrice de trafic moyenne, figée toute la journée. H2 mesure si l'agent
  *s'adapte* réellement, au-delà d'une bonne répartition fixe. Elle a été ajoutée au vu des seuls
  résultats des références, avant toute évaluation d'agent sur le test (voir § 5.1).

---

## 2. Modélisation

### 2.1 Réseau, chemins et trafic

**Topologies.** Nous utilisons deux graphes **orientés** : chaque lien physique est full-duplex et a une
capacité par sens.

| Topologie | Nœuds | Liens | Paires OD | Paires pilotées | Part du volume pilotée | Dim. action A | Dim. action B |
|---|---|---|---|---|---|---|---|
| `toy6` | 6 | 9 | 30 | 12 | 74,9 % | 36 | 18 |
| `abilene10` | 10 | 16 | 90 | 24 | 57,7 % | 72 | 32 |

- **`toy6`** est un anneau de liens à forte capacité (25 à 40 unités) traversé par trois cordes à
  10 unités.
- **`abilene10`** est inspiré du réseau Abilene (Chicago fusionné avec Indianapolis). Le cœur est à
  40 unités ; le lien STTL–DNVR est réduit à 10 unités et trois raccourcis à 10 unités sont ajoutés
  (LOSA–DNVR, DNVR–IPLS, KSCY–ATLA), absents du réseau réel.

**Capacités hétérogènes, choisies volontairement.** Avec des capacités uniformes, le plus court chemin
ou l'ECMP sont presque optimaux, et il n'y a rien à apprendre. Nous avons donc fait passer le **plus
court chemin en nombre de sauts par des liens faibles**. Un test unitaire vérifie cette propriété.

**Chemins candidats.** Chaque paire a K = 3 chemins (moins si le graphe n'en offre pas : on utilise
alors un masque). Ils sont choisis parmi les chemins simples de `networkx.shortest_simple_paths`, de
façon gloutonne : on minimise d'abord le **chevauchement d'arcs** avec les chemins déjà retenus, puis la
longueur. L'allongement est limité à 2 sauts de plus que le chemin minimal. Trois chemins qui
partageraient le même goulot ne donneraient aucune liberté réelle.

**Trafic.** La matrice de base suit un **modèle de gravité** (Roughan, 2005) :
- sur `abilene10`, les masses sont les populations des métropoles desservies ;
- sur `toy6`, les masses sont log-normales.

Un épisode est une **journée de 96 pas de 15 minutes**. La demande combine :
- un profil diurne, avec un creux la nuit, des pics à 9 h et 20 h et un plateau l'après-midi ;
- un bruit log-normal **AR(1)** (ρ = 0,8), sans lequel la demande passée ne permettrait pas de prédire
  la demande suivante ;
- des **pics soudains**, en nombre 1 + Poisson(2) par jour, sur 1 ou 2 paires, avec un facteur ×2 à ×4
  pendant 2 à 8 pas.

**Paires pilotées et trafic de fond.** Seules les **plus grosses paires** sont pilotées par l'agent. Le
reste du trafic suit le routage IGP par défaut, OSPF avec des poids **InvCap** (coût = 1/capacité),
pour toutes les méthodes. Ce choix est réaliste et a été motivé par un essai préliminaire (non conservé dans le dépôt). En
routant le fond au nombre de sauts, le raccourci faible d'`abilene10` était saturé par le seul trafic de fond, et la
MLU de l'optimum égalait ce plancher à 100 % des pas : le problème devenait trivial.

**Niveaux de charge.** Les charges {0,4 ; 0,7 ; 0,9 ; 1,1} sont définies comme la MLU moyenne de
l'ECMP sur des jours **d'entraînement** sans pic. Le modèle étant linéaire en l'échelle du trafic, la
calibration est exacte et n'utilise aucune donnée de test.

**Séparation des données.** Les jours d'entraînement, de validation (4 par case) et de test (30 par case,
soit 240 jours) viennent de flux de seeds disjoints. Ils sont figés sur disque et partagés par toutes les
méthodes. Le jeu **hors distribution** (OOD) utilise une autre matrice de gravité et des pics plus forts
(×5 à ×6) et plus longs (6 à 12 pas).

### 2.2 Processus de décision

- **État.** L'observation est normalisée et contient :
  - les demandes des paires pilotées, divisées par une constante fixée sur l'entraînement ;
  - l'utilisation de chaque arc **au pas précédent**, ce qui respecte la causalité ;
  - l'heure, encodée par sin/cos.

  **Choix d'information :** l'agent voit la demande **du pas précédent** (`demand_info = previous`). Un
  opérateur mesure en effet la matrice de trafic sur l'intervalle écoulé et ne connaît pas celle qui
  arrive. La variante où l'agent voit la demande courante est étudiée en ablation.
- **Action, forme A : parts par chemin.** L'agent produit un vecteur `a ∈ [−1, 1]^{P×K}`. Les parts
  sont `x_p = softmax_masqué(τ · a_p)`, avec τ = 3 : le rapport maximal entre deux chemins vaut e⁶, ce
  qui permet de concentrer le trafic sans saturer le softmax. Le softmax est invariant si l'on ajoute
  une constante à toutes les composantes d'une paire : une direction par paire est donc redondante.
  Nous l'acceptons pour rester fidèles à l'énoncé.
- **Action, forme B : poids des liens.** L'agent produit un vecteur `a ∈ [−1, 1]^{arcs}`, transformé en
  poids `w = exp(2a)`. Le coût d'un chemin est la somme de ses poids, et les parts sont
  `softmin(coût / 0,5)`, comme le routage « softmin » de Valadarsky et al. (2017). La dimension de
  l'action est 2 à 2,3 fois plus petite qu'en forme A. En contrepartie, des poids partagés ne peuvent pas
  réaliser n'importe quelle répartition. À l'évaluation, nous rapportons aussi la variante **OSPF/ECMP
  stricte** des mêmes poids (partage égal entre les chemins de coût minimal). Cette variante est
  constante par morceaux, donc inutilisable pour l'apprentissage.
- **Récompense.** `r_t = −MLU_t`, avec `MLU_t = max_e load_e / c_e` et
  `load = Aᵀ(d ⊙ x) + fond`, soit une simple somme de flux. La MLU peut dépasser 1 : ce modèle fluide
  sans files d'attente mesure alors la surcharge. Deux options servent aux ablations :
  - une version **lissée** par log-sum-exp, qui donne un gradient à plusieurs liens et pas seulement au
    goulot ;
  - une **pénalité de changement de routage**, car un routage qui oscille est coûteux et instable
    (Kandula et al., 2005).
- **Épisode.** Une journée. La fin de journée est une **troncature** et non un état terminal : le
  bootstrap y est fait avec V(s_T) (Pardo et al., 2018).

### 2.3 Remarque de fond : un problème presque myope
Le trafic est **exogène** : le routage choisi aujourd'hui ne change pas la demande de demain. Si la
demande courante était connue, un **LP résolu à chaque pas** serait optimal, sans aucun RL. L'intérêt
d'un agent tient donc à deux choses :
1. **décider sans connaître la demande à venir** et anticiper à partir du passé ;
2. **décider vite**, en une passe dans un petit réseau de neurones.

C'est pourquoi nous comparons l'agent non seulement à l'ECMP, mais aussi à un **LP oracle** (borne
inférieure, qui connaît la demande courante) et à un **LP(t−1)**. Le LP(t−1) applique au pas t la
solution optimale du pas t−1 : c'est ce qu'un opérateur peut réellement déployer.

---

## 3. Organisation

### 3.1 Planning de la semaine (prévisionnel)

| Jour | Objectifs | Livrables du jour |
|---|---|---|
| Lundi | Lecture du sujet et des références ; audit des pièges (`docs/hidden_aspects.md`) ; choix de modélisation ; mise en place du dépôt, de l'environnement Python et de l'intégration des tests | Plan validé, squelette du dépôt |
| Mardi | Topologies, chemins, générateur de trafic, calibration ; environnement Gymnasium et tests (`check_env`) | Tag `v0.1-env` |
| Mercredi | Références (SP, ECMP, InvCap, LP en deux étapes, LP(t−1), glouton, flot multi-commodités), métriques, pipeline d'évaluation ; Acteur-Critique maison | Tags `v0.2-baselines`, `v0.3-a2c` |
| Jeudi | SAC et TD3 (SB3), recherche d'hyperparamètres sur la validation ; hypothèses figées ; lancement de la grille principale et des ablations | Tags `v0.4-sb3`, `v0.5-experiments` |
| Vendredi | Évaluation, robustesse (OOD, panne de lien), figures et tableaux, rédaction du rapport, relecture croisée, reproduction dans un environnement propre | Tag `v1.0-report` |

### 3.2 Répartition des rôles

| Membre | Rôle principal | Contributions |
|---|---|---|
| BOUKAKIOU Rayan | Environnement et données | `topology.py`, `paths.py`, `traffic.py`, `env.py`, tests de l'environnement |
| HAMROUN Mouhamed Ali | Références et optimisation | `baselines.py` (LP HiGHS, glouton, flot multi-commodités), `metrics.py`, temps de calcul |
| HAMZA Omar | Acteur-Critique maison | `agents/ac_gaussian.py`, tests (log-prob, GAE), ablations |
| LADOUL Mahdi | Algorithmes avancés et expériences | `agents/sb3_runner.py`, recherche d'hyperparamètres, orchestration de la grille, reproductibilité |
| SOUAYEB Oussama | Analyse et figures | `make_figures.py`, tests statistiques (Wilcoxon, Holm, bootstrap), tableaux |
| ZIADI Idriss Yacine | Rédaction et reproductibilité | rédaction du rapport et du README, relecture finale, reproduction dans un environnement propre |

Les décisions de modélisation sont tracées dans `docs/` (audit des pièges, hypothèses).

---

## 4. Choix techniques

### 4.1 Environnement
Nous utilisons **Gymnasium** et **NetworkX**, et tout tourne en CPU.
- **Calcul des charges.** La charge des liens est un produit matriciel avec une matrice d'incidence
  chemin→arc précalculée.
- **Deux implémentations, une seule logique.** Un environnement vectorisé simule N journées en
  parallèle en NumPy ; il sert à l'Acteur-Critique maison et à toutes les évaluations. L'environnement
  Gymnasium standard (SB3, `check_env`) délègue à un lot de taille 1. Les deux partagent donc exactement
  le même code, ce qu'un test vérifie.
- **LP.** Les LP utilisent `scipy.optimize.linprog` (HiGHS). Un LP « min MLU » a en général une infinité
  de solutions optimales. Une **deuxième étape** choisit, parmi elles, celle qui minimise l'utilisation
  totale, ce qui rend les parts du LP et de LP(t−1) bien définies.

### 4.2 Algorithmes
- **Acteur-Critique gaussien, codé par le groupe** (`src/te_rl/agents/ac_gaussian.py`, PyTorch), dans
  l'esprit d'A2C (Mnih et al., 2016) :
  - **Acteur :** un MLP 2×64 produit la moyenne μ(s). Le log-σ est appris, indépendant de l'état et
    borné dans [−5 ; 0,5]. L'action exécutée est `a = tanh(u)` avec `u ~ N(μ, σ)`. Le log-prob inclut la
    **correction jacobienne** `−Σ log(1 − tanh²u)` sous une forme numériquement stable (testée contre
    `TransformedDistribution`).
  - **Critique :** un MLP qui estime V(s).
  - **Apprentissage :** 8 journées en parallèle, rollouts de 8 pas, avantage GAE (Schulman et al., 2016 ; γ = 0,9, λ = 0,95)
    avec bootstrap correct à la troncature.
  - **Stabilisation :** normalisation des observations (statistiques gelées à l'évaluation) et des
    avantages, clipping du gradient, initialisation orthogonale, taux d'apprentissage séparés pour
    l'acteur et le critique.
  - **Variante bandit contextuel :** avec γ = 0, l'agent optimise uniquement la récompense immédiate.
- **SAC** (Haarnoja et al., 2018) **et TD3** (Fujimoto et al., 2018), implémentés par
  Stable-Baselines3 (Raffin et al., 2021, `device="cpu"`), avec le même réseau 2×64 et le même γ.
  - Les observations sont normalisées par `VecNormalize`, dont les statistiques sont sauvegardées avec
    chaque checkpoint et gelées à l'évaluation.
  - L'entropie cible de SAC reste celle par défaut, −dim(A), soit −18 à −72 ici selon la forme et la topologie. Elle est discutée au § 6.
- **Budget identique** pour tous : **150 000 pas d'environnement**, soit environ 1 560 journées. SAC et
  TD3 font une mise à jour de gradient par pas, ce qui coûte bien plus cher en temps CPU que l'AC maison.
  Nous ajoutons donc un **AC-long** à 2 millions de pas, dont le coût CPU reste inférieur à celui de SAC.
  Cela donne une comparaison à temps de calcul égal ou inférieur pour l'AC.
- **Sélection de modèle.** La même règle s'applique à tous : évaluation déterministe périodique sur les
  jours de validation, et on retient le meilleur checkpoint. Le test n'est jamais utilisé pour choisir.
- **Seeds.** Les résultats de RL varient fortement d'une seed à l'autre (Henderson et al., 2018) : il y
  a 5 seeds (0 à 4) par configuration. Les seeds sont fixées pour NumPy, PyTorch,
  l'environnement et SB3. PyTorch tourne sur un seul thread en mode déterministe : un test vérifie que
  deux entraînements identiques produisent la même courbe.

### 4.3 Hyperparamètres
La recherche a été faite **uniquement sur la validation**, sur `toy6`, avec la forme A et des seeds
(100, 101) distinctes des seeds finales. Les détails sont dans `results/tables/table_hpsearch.md`.

| Hyperparamètre | AC maison (parts / poids) | SAC | TD3 |
|---|---|---|---|
| Réseau | MLP 2×64, tanh | MLP 2×64 (défaut SB3) | MLP 2×64 (défaut SB3) |
| Environnements parallèles | 8 | 1 | 1 |
| Longueur des rollouts | 8 pas | – | – |
| γ / λ (GAE) | 0,9 / 0,95 | 0,9 / – | 0,9 / – |
| Taux d'apprentissage | acteur 1e-3, critique 1e-3 | 1e-3 | 1e-3 |
| Entropie | coefficient 0 ; log σ initial −0,5, borné dans [−5 ; 0,5] | automatique, cible −dim(A) | – (bruit d'action σ = 0,1) |
| Clipping du gradient | 0,5 | – | – |
| Tampon de rejeu / lot | – | 300 000 / 256 | 300 000 / 256 |
| Démarrage de l'apprentissage | – | 5 000 pas | 5 000 pas |
| τ (cible) / délai de politique | – | 0,005 / – | 0,005 / 2 |
| Budget | 150 000 pas (variante longue : 2 000 000) | 150 000 pas | 150 000 pas |
| Évaluation sur la validation | tous les 10 000 pas (longue : 50 000) | tous les 10 000 pas | tous les 10 000 pas |

Les réglages retenus sont ceux qui avaient la meilleure MLU de validation : pour l'AC, LR 1e-3 sans
bonus d'entropie et log σ initial −0,5 (0,427 contre 0,439 à 0,453 pour les autres réglages) ; pour SAC,
LR 1e-3 (0,434 contre 0,454). Pour TD3, les deux LR sont proches (0,516 et 0,522) ; nous avons gardé
1e-3. Pour SAC et TD3, seul le taux d'apprentissage a été réglé, avec un budget réduit à 50 000 pas
(contre 150 000 pour l'AC). Le tableau complet, avec les valeurs effectivement utilisées par chaque run, est généré dans
`results/tables/table_hyperparams.md`.

*Transparence.* Les 20 runs de la recherche d'hyperparamètres ont été lancés alors que le code SB3
n'était pas encore commité : leur `meta.json` porte la marque `-dirty`. Ce code a ensuite été commité
tel quel. Les 80 runs de la grille principale et les 30 runs d'ablation ont tous été lancés sur un
commit propre.

---

## 5. Expériences et résultats

### 5.1 Protocole
- **Grille principale** : {AC, SAC, TD3} × {forme A, forme B} × {`toy6`, `abilene10`} × 5 seeds, plus
  l'AC-long (2 M pas) dans les deux formes. Cela fait 80 runs.
- **Évaluation** : 30 jours de test par case (4 charges × avec/sans pics) et par topologie, soit 240 jours
  par topologie. Toutes les méthodes voient exactement les mêmes jours. Les agents sont évalués en mode
  **déterministe** (`tanh(μ)`) avec le checkpoint retenu sur la validation ; le mode stochastique est
  rapporté à part (§ 5.4).
- **Statistiques** : Wilcoxon apparié sur les jours (agent moyenné sur les 5 seeds), correction de Holm,
  IC 95 % par bootstrap hiérarchique (on rééchantillonne les seeds, puis les jours).
- **Chronologie** : les hypothèses ont été versionnées (`docs/hypothesis.md`) avant le lancement de la
  grille finale. H2 a été formulée après avoir vu uniquement les résultats des **références** sur le
  test, avant tout résultat d'agent. Tout ce qui n'est pas dans ce document est qualifié
  d'**exploratoire**.
- **Noms** : dans les tableaux générés, « Greedy(t-1) » désigne le glouton(t−1) et « LP-static » le LP
  statique.
- Tous les chiffres ci-dessous sont lus dans `results/tables/`, générés par `scripts/make_figures.py` à
  partir des CSV de `results/csv/`.

### 5.2 Les références : il y a une marge, et un LP statique en capture déjà l'essentiel

| MLU moyenne, test avec pics, charge 0,9 | `toy6` | `abilene10` |
|---|---|---|
| SP (plus court chemin) | 0,658 | 1,401 |
| ECMP-K (égal sur les K chemins) | 0,957 | 0,939 |
| ECMP-min (égal sur les plus courts) | 0,570 | 1,401 |
| OSPF-InvCap | 0,658 | 0,651 |
| LP-static (matrice moyenne, figé) | 0,455 | 0,489 |
| Glouton(t−1) | 0,418 | 0,450 |
| LP(t−1) | 0,421 | 0,465 |
| LP-oracle (borne inférieure) | 0,381 | 0,438 |

- **La marge existe.** L'ECMP-K est à +151 % (`toy6`) et +114 % (`abilene10`) du LP oracle, à toutes les
  charges (`table_gap_pics.md`). L'ECMP-K est mauvais car il envoie un tiers du trafic sur des détours
  qui traversent les liens faibles de capacité 10.
- **Un routage fixe bien choisi en capture la plus grande partie.** LP-static n'est qu'à +17 à +20 %
  (`toy6`) et +11 à +12 % (`abilene10`) de l'oracle.
- **La réaction au pas précédent suffit presque.** LP(t−1) est à +11 % (`toy6`) et +6 % (`abilene10`) ;
  le glouton(t−1) fait un peu mieux (+10 % et +3 %).
- **Restreindre le routage à K = 3 chemins coûte peu** : +0,2 % sur `abilene10` et +5,7 % sur `toy6`
  par rapport au flot multi-commodités optimal sur tout le graphe (`table_mcf.md`).

### 5.3 Résultat principal : MLU des agents

![Figure centrale](../results/figures/central_mlu_vs_load.png)

*Figure 1 — MLU moyenne (haut) et écart au LP oracle (bas) selon la charge, test avec pics. Barres :
IC 95 % (bootstrap hiérarchique pour les agents).*

| MLU moyenne, test avec pics [IC 95 %] | `toy6` @ 0,7 | `toy6` @ 0,9 | `toy6` @ 1,1 | `abilene10` @ 0,7 | `abilene10` @ 0,9 | `abilene10` @ 1,1 |
|---|---|---|---|---|---|---|
| ECMP-K | 0,730 | 0,957 | 1,151 | 0,733 | 0,939 | 1,145 |
| LP-static | 0,342 | 0,455 | 0,540 | 0,382 | 0,489 | 0,593 |
| LP(t−1) | 0,321 | 0,421 | 0,507 | 0,365 | 0,465 | 0,569 |
| LP-oracle | 0,290 | 0,381 | 0,458 | 0,343 | 0,438 | 0,535 |
| **AC-parts** (150 k pas) | 0,421 [0,385 ; 0,477] | 0,550 [0,509 ; 0,601] | 0,673 [0,630 ; 0,723] | 0,418 [0,399 ; 0,438] | 0,537 [0,512 ; 0,564] | 0,655 [0,626 ; 0,685] |
| AC-poids | 0,413 | 0,544 | 0,654 | 0,448 | 0,567 | 0,699 |
| AC-parts[long] (2 M pas) | 0,380 | 0,500 | 0,600 | 0,379 | 0,478 | 0,583 |
| SAC-parts | 0,393 | 0,510 | 0,611 | 0,406 | 0,512 | 0,622 |
| TD3-parts | 0,431 | 0,555 | 0,660 | 0,441 | 0,556 | 0,674 |

Le tableau complet (toutes les méthodes, les 4 charges, avec et sans pics, IC) est dans
`results/tables/table_main_pics.md` et `table_main_sans_pics.md`. Sans pics, les MLU sont plus basses
de 1 à 13 % selon la méthode (4 à 10 % pour AC-parts). Le classement est très proche : seules des
méthodes voisines échangent leur place.

**Tests des hypothèses pré-enregistrées** (`table_hypotheses.md`) :

| Case | MLU AC-parts | Référence | Réduction vs référence (négative = AC moins bon) | Seeds sous la référence | p Holm | Verdict |
|---|---|---|---|---|---|---|
| H1, `toy6` 0,7 / 0,9 / 1,1 | 0,421 / 0,550 / 0,673 | ECMP-K | 42,4 / 42,5 / 41,5 % | 5/5 partout | 5,6·10⁻⁹ | **soutenue** |
| H1, `abilene10` 0,7 / 0,9 / 1,1 | 0,418 / 0,537 / 0,655 | ECMP-K | 42,9 / 42,8 / 42,8 % | 5/5 partout | 5,6·10⁻⁹ | **soutenue** |
| H2, `toy6` 0,7 / 0,9 / 1,1 | idem | LP-static | −22,9 / −21,1 / −24,7 % | 0/5 partout | 1 | **non soutenue** |
| H2, `abilene10` 0,7 / 0,9 / 1,1 | idem | LP-static | −9,7 / −9,8 / −10,4 % | 0/5 partout | 1 | **non soutenue** |

(p = 5,6·10⁻⁹ est la plus petite p-valeur possible pour un Wilcoxon unilatéral sur 30 jours, multipliée
par 6 par Holm : les 30 jours vont tous dans le même sens.)

**Comparaisons exploratoires** (`table_exploratory.md`, Holm sur toute la famille) :
- **AC-parts face aux références causales** : il reste derrière LP(t−1), de +31 à +33 % sur `toy6` et de
  +15 à +16 % sur `abilene10`, et derrière le glouton(t−1).
- **AC-long, à 2 M pas** : il réduit l'écart sur `abilene10`. Il fait légèrement mieux que LP-static
  (−0,8 %, −2,3 %, −1,6 %), mais ce n'est **pas significatif** après Holm (p = 1 ; 0,45 ; 0,18). Il reste
  derrière LP(t−1) (+2,5 à +3,7 %). Sur `toy6`, AC-long reste 10 à 11 % au-dessus de LP-static.
- **SAC-parts face à AC-parts, à budget égal en pas** : SAC fait mieux sur les 6 cases (−3,1 à −9,2 %,
  p Holm = 4,5·10⁻⁸), mais pour un coût de calcul 68 à 77 fois plus élevé (§ 5.6). Il reste derrière
  LP-static (+4,6 à +14,7 %).
- **TD3-parts** : il ne fait pas mieux que AC-parts (+0,8 à +5,3 % sur 5 cases sur 6, aucune différence
  significative).

### 5.4 Formes d'action et modes d'évaluation

![Formes d'action](../results/figures/action_forms.png)

*Figure 2 — Forme A (parts) contre forme B (poids des liens), test avec pics, charges 0,7 à 1,1.*

- **Sur `abilene10`**, la forme A fait mieux pour tous les algorithmes : AC 0,537 contre 0,572, SAC
  0,513 contre 0,574, TD3 0,557 contre 0,614, AC-long 0,480 contre 0,517. La différence est
  significative pour l'AC (−5,3 à −6,6 %, p Holm ≤ 7,1·10⁻⁷).
- **Sur `toy6`**, la forme B est légèrement meilleure pour l'AC (0,537 contre 0,548), mais l'écart est
  faible (1 à 3 % selon la charge). La forme A reste meilleure pour SAC, TD3 et AC-long.
- **La variante OSPF/ECMP stricte** des mêmes poids appris (partage égal entre les chemins de coût
  minimal) dégrade un peu la MLU (AC sur `abilene10` : 0,595 contre 0,572). Elle reste bien meilleure
  que l'ECMP-K : les poids appris sont donc déployables dans un IGP classique, avec une perte modérée.
- **Évaluation stochastique.** Échantillonner l'action plutôt que prendre la moyenne dégrade la MLU
  (AC sur `abilene10` : 0,562 contre 0,537) et multiplie le churn par 7 (0,225 contre 0,030). Pour TD3,
  les deux modes sont identiques, car sa politique SB3 est déterministe par construction
  (`table_forms_modes.md`).

### 5.5 Métriques secondaires (charge 0,9, test avec pics)

| | `toy6` AC-parts | `toy6` SAC-parts | `toy6` LP(t−1) | `abilene10` AC-parts | `abilene10` AC-long | `abilene10` SAC-parts | `abilene10` LP(t−1) | `abilene10` ECMP-K |
|---|---|---|---|---|---|---|---|---|
| MLU p95 | 1,069 | 0,998 | 0,770 | 0,906 | 0,802 | 0,824 | 0,754 | 1,534 |
| MLU moyenne aux heures de pointe | 0,828 | 0,759 | 0,638 | 0,803 | 0,712 | 0,742 | 0,699 | 1,414 |
| Pas en surcharge (MLU > 1) | 4,8 % | 3,4 % | 1,9 % | 2,3 % | 1,3 % | 1,3 % | 0,3 % | 46,2 % |
| Trafic hors capacité | 0,48 % | 0,43 % | 0,21 % | 0,09 % | 0,02 % | 0,03 % | 0,01 % | 1,89 % |
| Réaction médiane (pas de 15 min) | 4 | 4 | 1 | 5 | 3 | 3 | 1 | 5 |
| Pics résorbés | 0 % | 2 % | 95 % | 10 % | 33 % | 29 % | 100 % | 0 % |
| Churn ‖Δx‖₁ moyen | 0,038 | 0,156 | 0,228 | 0,025 | 0,034 | 0,147 | 0,157 | 0 |

Les heures de pointe sont les pas où le profil diurne atteint au moins 80 % de son maximum.

![Réaction aux pics](../results/figures/reaction_time.png)

*Figure 3 — Temps de réaction moyen aux pics « impactants » (le pic fait monter la MLU de la méthode de
plus de 10 %). Un pic est résorbé quand la MLU revient à moins de 1,1 × celle du LP oracle avant la fin
du pic ; sinon, le temps est censuré à la durée du pic.*

- **Les agents réagissent mal aux pics.** LP(t−1) et le glouton(t−1) résorbent 84 à 100 % des pics,
  en un pas en médiane, ce qui est le minimum possible en mode `previous`. L'AC-parts n'en résorbe que 0 à 10 %.
- **L'AC change très peu son routage.** Son churn est 4 à 6 fois plus faible que celui du LP(t−1) et de
  SAC. Les figures 4 et 5 montrent pourquoi.

![Journée type](../results/figures/timeseries_day.png)

*Figure 4 — MLU au fil d'une journée de test (charge 0,9, première journée avec pics). Bandes rouges :
pics.*

![Parts apprises](../results/figures/splits_spike.png)

*Figure 5 — Parts de trafic sur une paire touchée par un pic, même journée, seed 0. L'AC-parts garde
plus de 96 % du trafic de cette paire sur un seul chemin toute la journée ; SAC et le LP oracle redistribuent le trafic
en continu.*

Les cartes d'utilisation des liens (`heatmap_util_*.png`, `network_util_*.png`) confirment ce tableau.
L'ECMP-K sature les liens de capacité 10 (LOSA–DNVR, DNVR–IPLS ; utilisation moyenne 0,73 à 0,86 sur la
journée type). L'AC-parts les décharge nettement, mais pas comme le LP oracle : il utilise encore
ATLA→KSCY (0,38 contre 0,05 pour l'oracle) et LOSA–DNVR (0,21 contre 0,01), évite DNVR–IPLS que
l'oracle utilise (0,28 à 0,30), et charge davantage les liens du cœur SNVA→LOSA (0,50 contre 0,37) et
LOSA→HSTN (0,53 contre 0,43) (`util_day_*.csv`).

### 5.6 Coûts de calcul

| | AC-parts | AC-parts[long] | SAC-parts | TD3-parts | LP (2 étapes) |
|---|---|---|---|---|---|
| Entraînement, temps CPU (`abilene10`, par seed) | 23 s | 270 s | 1 764 s | 934 s | – |
| Mises à jour de gradient | 2 344 | 31 250 | 145 000 | 145 000 | – |
| Décision, médiane (`abilene10`) | 0,038 ms | – | 0,159 ms | 0,119 ms | 3,33 ms |

- **À budget égal en pas d'environnement**, SAC coûte 68 à 77 fois plus de temps CPU que l'AC maison
  (`toy6` et `abilene10`). Il
  fait une mise à jour de gradient par pas, contre une mise à jour pour 64 pas pour l'AC. Même l'AC-long
  à 2 M pas coûte 6,5 fois moins que SAC à 150 k pas (`table_budget.md`).
- **En décision**, l'inférence de l'AC est environ 90 fois plus rapide que le LP en deux étapes (et
  44 fois plus rapide que le LP en une étape, 1,67 ms). Mais à l'échelle de nos réseaux, quelques
  millisecondes restent négligeables devant un pas de 15 minutes (`table_timing.md`).

### 5.7 Ablations de l'AC maison (`abilene10`, forme A, 600 000 pas, 5 seeds)

![Ablations](../results/figures/ablations.png)

*Figure 6 — MLU moyenne des variantes, test avec pics, charges 0,7 à 1,1, IC 95 %.*

| Variante | MLU [IC 95 %] | Δ vs référence | p Holm |
|---|---|---|---|
| Référence (γ = 0,9) | 0,489 [0,469 ; 0,509] | – | – |
| γ = 0 (bandit contextuel) | 0,479 [0,461 ; 0,497] | −2,0 % | 1,7·10⁻¹⁴ |
| Sans utilisation des liens à t−1 | 0,485 [0,466 ; 0,504] | −0,7 % | 6,0·10⁻⁵ |
| Demande courante d(t) au lieu de d(t−1) | 0,484 [0,464 ; 0,503] | −1,1 % | 2,4·10⁻⁸ |
| Récompense lissée (log-sum-exp) | 0,494 [0,474 ; 0,515] | +1,1 % | 6,2·10⁻¹⁰ |
| Pénalité de churn (coefficient 0,05) | 0,496 [0,476 ; 0,516] | +1,4 % | 2,2·10⁻¹² |

Toutes les différences sont significatives (Wilcoxon bilatéral sur les jours × charges), car
l'appariement sur des jours identiques rend le test très puissant. Mais **les effets sont tous
inférieurs à 2,5 %**, et les IC des variantes se recouvrent largement.

### 5.8 Robustesse : hors distribution et panne de lien

**Hors distribution** (`table_ood.md`) : autre matrice de gravité, pics plus forts (×5 à ×6) et plus longs, agents non
réentraînés.

| MLU, charge nominale 0,7, avec pics forts | `abilene10` | `toy6` |
|---|---|---|
| ECMP-K | 1,215 | 0,674 |
| LP-static (matrice nominale) | 0,680 | 0,689 |
| LP(t−1) | 0,500 | 0,618 |
| LP-oracle | 0,465 | 0,617 |
| AC-parts | 0,785 | 0,668 |
| AC-parts[long] | 0,870 | 0,678 |
| SAC-parts | 0,672 | 0,658 |

- **Sur `abilene10`**, l'AC-parts se dégrade fortement : il passe de +22 % à +69 % au-dessus de
  l'oracle. L'AC-long a une moyenne encore plus haute (0,870), mais elle tient surtout à une seed
  (seed 0 : 1,35 ; les autres : 0,65 à 0,87) ; l'écart avec l'AC-parts n'est pas significatif (IC 95 %
  [0,69 ; 1,14] contre [0,72 ; 0,87]). SAC tient mieux (0,672), au niveau de LP-static. Les méthodes qui re-optimisent
  (LP(t−1), glouton) restent à 5 à 8 % de l'oracle.
- **Sur `toy6`**, la nouvelle matrice rend le problème presque trivial : toutes les méthodes sont entre
  0,617 et 0,689, et l'ECMP-K est même meilleur que LP-static.

**Panne d'un lien** (`table_failure.md`, charges 0,7 et 0,9, avec pics). Le lien retenu est, par une
règle fixe, le plus utilisé par l'ECMP-K : LOSA–DNVR sur `abilene10`, B–E sur `toy6`. Les parts des
chemins coupés sont renormalisées sur les chemins survivants, sans réentraînement.
- **Sur `abilene10`**, l'AC-parts (0,500) fait moins bien que l'ECMP-K (0,447), qui bénéficie de la
  disparition du raccourci faible qu'il saturait, et que LP-static (0,459). SAC-parts : 0,477 ;
  LP(t−1) : 0,415 ; oracle : 0,390.
- **Sur `toy6`**, l'AC-parts (0,582, +53 % au-dessus de l'oracle) fait moins bien que SP (0,530) ;
  l'AC-poids s'adapte mieux (0,480).

---

## 6. Analyse

### 6.1 Verdict sur les hypothèses
- **H1 est soutenue** dans les 6 cases. L'Acteur-Critique gaussien réduit la MLU moyenne d'environ
  **42 %** par rapport à l'ECMP sur les K chemins. Le résultat est significatif après correction de Holm
  et vérifié pour chacune des 5 seeds. La réponse à la question du sujet est donc **oui** : l'agent
  répartit le trafic nettement mieux qu'une répartition égale fixe.
- **H2 n'est pas soutenue** dans les 6 cases. L'AC-parts fait **moins bien qu'un LP statique** résolu
  une seule fois sur la matrice moyenne : environ 10 % moins bien sur `abilene10` et 21 à 25 % moins bien
  sur `toy6`, et aucune seed ne fait mieux. **Le gain de H1 vient donc d'une bonne répartition
  *moyenne*, pas d'une adaptation à l'état du réseau.** Battre l'ECMP-K est facile ici, car l'ECMP-K
  envoie un tiers du trafic sur des liens faibles.

### 6.2 Cas d'échec et diagnostic
1. **Une politique quasi statique.** À la charge 0,9, le churn de l'AC-parts (0,025 à 0,038) est environ 6 fois
   plus faible que celui de LP(t−1) (0,157 à 0,228). Sur la paire de la figure 5, l'agent laisse plus de
   96 % du trafic sur un seul chemin toute la journée, pics compris. Ce n'est pas vrai de toutes les
   paires : sur l'autre paire touchée par un pic ce jour-là (IPLS→HSTN), la part du chemin 1 varie entre
   50 et 98 %. La politique n'est donc pas strictement constante, mais elle varie peu. Il ne résorbe donc presque aucun pic (0 à 10 %). En
   pratique, l'agent a appris une bonne répartition **fixe**, sans exploiter son observation.
2. **Pourquoi l'état est ignoré.** Nous voyons trois causes, cohérentes avec nos mesures mais que nous
   n'avons pas toutes isolées :
   - *Le signal d'avantage est dominé par la demande exogène.* La MLU varie surtout avec l'heure et la
     charge, pas avec l'action. Une fonction de valeur V(s) imparfaite laisse donc beaucoup de variance
     dans l'avantage. L'ablation γ = 0 (−2,0 %) va dans ce sens : le problème est essentiellement myope,
     et γ > 0 ajoute surtout du bruit.
   - *L'exploration est indépendante de l'état*, avec un σ commun pour 36 à 72 dimensions. Le gradient de
     politique apprend d'abord la direction moyenne, qui suffit à battre l'ECMP-K.
   - *Une observation peu informative ne change presque rien.* Retirer l'utilisation à t−1 (−0,7 %) ou
     donner la demande courante (−1,1 %, alors que l'oracle sait exactement quoi en faire) ne change le
     résultat qu'à la marge. Si l'agent exploitait vraiment l'état, voir d(t) devrait beaucoup l'aider.
3. **Diagnostic post-hoc : la saturation du softmax** (exploratoire, ajouté **après** avoir vu les
   résultats ; `configs/experiments/diagnostic.yaml`, `table_diagnostic.md`). Avec τ = 3, une action
   proche de ±1 donne des parts très concentrées, et `tanh` sature. Nous avons réentraîné l'AC-parts
   avec τ = 1 (5 seeds, 150 k et 2 M pas) :
   - la part du chemin principal passe de 0,78–0,86 à 0,63–0,64 ;
   - la MLU ne s'améliore que de 1,5 à 5,5 % (`abilene10` : 0,537 → 0,527 ; long 0,480 → 0,473 ;
     `toy6` : 0,548 → 0,533 ; long 0,493 → 0,466) ;
   - le churn reste bas (0,006 à 0,017).

   La saturation n'explique donc qu'une petite partie de l'écart. La cause principale reste une
   politique qui ne réagit pas à l'état.
4. **Variance entre seeds sur `toy6`.** Une seed (seed 4) atteint 0,639 en moyenne sur les charges 0,7 à
   1,1, contre 0,511 à 0,550 pour les autres. Cela explique l'IC très large à la charge 0,4
   ([0,221 ; 0,339]). La validation sur 4 jours seulement par case rend la sélection du checkpoint
   bruitée. La figure `learning_curves.png` montre aussi des courbes non monotones.
5. **Mauvaise généralisation.** Hors distribution sur `abilene10`, l'AC-parts passe de +22 % à +69 %
   au-dessus de l'oracle, et l'AC-long ne fait pas mieux (0,870 contre 0,785, écart non significatif et
   porté par une seed). C'est cohérent avec le point 1 : une répartition presque fixe, optimisée pour une
   matrice, ne vaut que pour cette matrice. Une répartition conçue pour être robuste à l'incertitude sur la
   demande (Applegate & Cohen, 2003) serait une référence plus exigeante sur ce point. De même, après une panne de lien, l'AC fait moins bien que des
   règles fixes simples.

### 6.3 Écart au LP
L'écart de l'AC-parts au LP oracle est d'environ **+22 %** sur `abilene10` et **+45 %** sur `toy6`.
Pour SAC, aux charges 0,7 à 1,1, il est de +16 à +18 % et de +33 à +35 %. Une partie de cet écart est irréductible en mode
`previous` : même LP(t−1) est à +6 % et +11 %. Le reste correspond à l'adaptation que l'agent n'a pas
apprise. L'AC-long, plus proche (+9 à +10 % sur `abilene10`), atteint le niveau de LP-static, mais pas
celui de LP(t−1). **Sur nos réseaux, aucun agent ne bat un LP résolu à chaque pas sur la dernière
matrice mesurée**, alors que ce LP coûte quelques millisecondes. L'avantage de vitesse de l'agent
(environ 90 fois plus rapide) n'a de valeur que si le LP devient trop lent, sur de grands réseaux ou à
des échelles de temps inférieures à la seconde, comme dans Teal ou RedTE.

### 6.4 Forme A (parts) contre forme B (poids)
- **La forme A est plus expressive** : elle peut réaliser n'importe quelle répartition sur les chemins
  candidats. Elle donne de meilleurs résultats sur `abilene10`, quel que soit l'algorithme.
- **La forme B a moins de dimensions** (32 contre 72) et produit des routages structurellement
  cohérents : des poids partagés entre les paires. Sur `toy6`, où la dimension est faible des deux côtés
  (18 contre 36), elle fait jeu égal avec la forme A pour l'AC. Elle se comporte aussi mieux après une
  panne sur `toy6` (0,480 contre 0,582).
- **La forme B est déployable avec un protocole standard.** La perte due au passage en OSPF strict est
  faible (+1 à +4 %).

### 6.5 Limites
- **Les réseaux sont petits** (6 et 10 nœuds) et le trafic est synthétique. Le modèle est fluide : il
  n'y a ni files d'attente, ni pertes, ni délais. Une MLU supérieure à 1 mesure une surcharge, pas un
  débit perdu.
- **Le problème est presque myope** (§ 2.3). Le RL n'a ici aucun avantage structurel sur un LP réactif.
  Un vrai couplage temporel (coût de reconfiguration, convergence du routage) rendrait la comparaison
  plus favorable au RL.
- **La recherche d'hyperparamètres est petite**, faite sur une seule topologie et avec 2 seeds. D'autres
  réglages (entropie de SAC, architecture, σ dépendant de l'état) pourraient changer le classement entre
  les agents, mais probablement pas le verdict sur H2, vu l'écart.
- **La validation** ne compte que 4 jours par case : la sélection du checkpoint est bruitée.
- **Le diagnostic τ = 1 est post-hoc.** Il n'a qu'une valeur exploratoire.
- Nous n'avons pas testé PPO, ni d'architecture exploitant la structure du graphe (réseaux de neurones
  sur graphes), comme le font les travaux récents.

---

## 7. Conclusion

Nous avons construit un environnement d'ingénierie de trafic à actions continues sur deux topologies
hétérogènes, avec du trafic diurne, des pics et des données de test strictement séparées. Nous l'avons
comparé à huit références, dont trois LP et un glouton.

L'Acteur-Critique gaussien codé par le groupe **répond positivement à la question du sujet**. Il réduit
la MLU d'environ 42 % par rapport à l'ECMP, sur les deux topologies et à toutes les charges testées, pour
chaque seed (H1 soutenue). Mais ce gain correspond à une **bonne répartition fixe**, et non à une
répartition adaptative. L'agent fait moins bien qu'un LP statique (H2 non soutenue) et que le LP réactif
appliqué avec un pas de retard. Il réagit peu aux pics et généralise mal hors distribution.

SAC fait un peu mieux à budget égal en pas, mais pour un coût de calcul environ 70 fois plus élevé.
Un AC entraîné plus longtemps rejoint le LP statique sur `abilene10`, sans significativité. La forme
d'action par parts est préférable sur le plus grand réseau. Les poids de liens appris sont, eux,
déployables en OSPF avec une perte faible.

Ces résultats rejoignent une remarque de la littérature. Quand le trafic est exogène et que l'optimiseur
est rapide, le RL sert surtout à **accélérer** ou **décentraliser** le TE, plutôt qu'à le rendre
meilleur. Trois pistes semblent les plus prometteuses :
- une exploration dépendante de l'état et une meilleure réduction de variance, par exemple une
  référence qui dépend de la demande ;
- des architectures sur graphes, pour généraliser à d'autres matrices et à d'autres topologies ;
- des scénarios où le LP est réellement trop lent ou trop coûteux à reconfigurer.

---

## Bibliographie

- Applegate, D. & Cohen, E. (2003). *Making intra-domain routing robust to changing and uncertain
  traffic demands*. ACM SIGCOMM.
- Fortz, B. & Thorup, M. (2000). *Internet traffic engineering by optimizing OSPF weights*. IEEE INFOCOM.
- Fujimoto, S., van Hoof, H. & Meger, D. (2018). *Addressing Function Approximation Error in
  Actor-Critic Methods*. ICML.
- Gui, F. et al. (2024). *RedTE: Mitigating Subsecond Traffic Bursts with Real-time and Distributed
  Traffic Engineering*. ACM SIGCOMM.
- Haarnoja, T. et al. (2018). *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement
  Learning with a Stochastic Actor*. ICML.
- Henderson, P. et al. (2018). *Deep Reinforcement Learning that Matters*. AAAI.
- Hopps, C. (2000). *Analysis of an Equal-Cost Multi-Path Algorithm*. RFC 2992.
- Kandula, S., Katabi, D., Davie, B. & Charny, A. (2005). *Walking the tightrope: responsive yet stable
  traffic engineering*. ACM SIGCOMM.
- Mnih, V. et al. (2016). *Asynchronous Methods for Deep Reinforcement Learning*. ICML.
- Pardo, F., Tavakoli, A., Levdik, V. & Kormushev, P. (2018). *Time Limits in Reinforcement Learning*.
  ICML.
- Raffin, A. et al. (2021). *Stable-Baselines3: Reliable Reinforcement Learning Implementations*. JMLR.
- Roughan, M. (2005). *Simplifying the synthesis of Internet traffic matrices*. ACM SIGCOMM CCR.
- Schulman, J. et al. (2016). *High-Dimensional Continuous Control Using Generalized Advantage
  Estimation*. ICLR.
- Valadarsky, A., Schapira, M., Shahaf, D. & Tamar, A. (2017). *Learning to Route*. ACM HotNets.
- Xu, Z. et al. (2018). *Experience-driven Networking: A Deep Reinforcement Learning based Approach*.
  IEEE INFOCOM.
- Xu, Z., Yan, F. Y., Singh, R., Chiu, J. T., Rush, A. M. & Yu, M. (2023). *Teal: Learning-Accelerated
  Optimization of WAN Traffic Engineering*. ACM SIGCOMM.

