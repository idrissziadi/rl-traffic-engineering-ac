# Audit des aspects cachés — Sujet 8 (TE à actions continues)

Ce document recense les aspects **non mentionnés explicitement** dans l'énoncé ni dans le cahier des
charges, qui conditionnent pourtant la validité du projet. Pour chacun : le problème, pourquoi il compte,
la décision prise et l'endroit où il est traité.

Sources : connaissances du domaine, vérifiées en ligne pour les références TE récentes (Teal, RedTE,
Learning to Route). La bibliographie est en fin de document.

Légende des emplacements : `env` = `src/te_rl/env.py`, `traffic` = `src/te_rl/traffic.py`,
`baselines` = `src/te_rl/baselines.py`, `metrics` = `src/te_rl/metrics.py`,
`ac` = `src/te_rl/agents/ac_gaussian.py`, `sb3` = `src/te_rl/agents/sb3_runner.py`,
`eval` = `src/te_rl/evaluate.py`, `R§n` = section n du rapport.

---

## A. Point de vue « chercheur en réseaux »

### 1. Le trafic est exogène : le problème est un bandit contextuel déguisé
- **Problème.** L'action (le routage) n'influence pas la demande future. La seule dépendance temporelle
  induite par l'action passe par l'« utilisation au pas précédent » dans l'observation, qui ne change pas
  la récompense future à demande donnée.
- **Pourquoi.** Avec γ > 0, le critique apprend surtout du bruit, puisque la valeur future ne dépend pas de
  l'action. Affirmer que « l'agent planifie » serait faux. L'intérêt de γ > 0 n'apparaît que s'il existe un
  vrai couplage temporel.
- **Décision.** Ablation explicite γ = 0 (bandit contextuel) contre γ = 0,9. On ajoute un couplage réel
  optionnel, la pénalité de changement de routage (aspect 9), qui donne un sens à γ > 0.
- **Où.** `ac` (paramètre `gamma`), expérience d'ablation, R§6.

### 2. Le vrai concurrent réaliste est le LP appliqué avec un pas de retard
- **Problème.** Si l'agent ne voit que la demande du pas précédent, le LP « par pas » sur la demande
  courante est un oracle clairvoyant, inatteignable. Un opérateur réel résout le LP sur la **dernière
  matrice mesurée** et l'applique à l'intervalle suivant.
- **Pourquoi.** Comparer l'agent seulement à SP et à ECMP surestime son intérêt. La question honnête est
  de savoir s'il fait mieux qu'un LP réactif, qui reste un algorithme non-RL simple.
- **Décision.** Ajout de la référence **LP(t−1)** : la solution du pas t−1 appliquée à la demande t. Elle
  ne coûte aucun calcul supplémentaire. Elle est présentée comme une référence secondaire, hors de
  l'hypothèse principale (qui reste fixée contre ECMP, conformément à l'énoncé).
- **Où.** `baselines`, tableaux principaux, R§6.

### 3. Dégénérescence du LP : solutions multiples
- **Problème.** `min θ` a souvent une infinité de solutions optimales. Seul le lien goulot est contraint,
  les autres parts sont arbitraires. La solution renvoyée par HiGHS dépend alors de détails numériques.
- **Pourquoi.** Cela ne change pas la MLU de l'oracle, mais rend LP(t−1), la stabilité du routage et
  les parts affichées instables, voire absurdes.
- **Décision.** LP en **deux étapes** : (1) `θ* = min MLU`, puis (2) `min Σ_e load_e / c_e` sous
  `load_e ≤ θ*(1+ε) c_e`. Les parts obtenues sont uniques en pratique et plus robustes.
- **Où.** `baselines.lp_split`, test unitaire, R§4.

### 4. L'optimum « sur chemins candidats » n'est pas l'optimum global
- **Problème.** Le LP n'est optimal que sur les K chemins précalculés. Un flot multi-commodités sur
  toutes les arêtes peut faire mieux.
- **Pourquoi.** Le « gap au LP » mesure l'écart dans l'espace d'actions de l'agent, pas l'écart à
  l'optimum du réseau. Il faut le dire.
- **Décision.** Calcul ponctuel d'un LP multi-commodités par arêtes sur un sous-échantillon de pas,
  pour chiffrer le coût de la restriction à K chemins.
- **Où.** `baselines.mcf_edge_lp`, un paragraphe dans R§6 (Limites).

### 5. Une MLU supérieure à 1 n'a pas de sens physique dans un modèle fluide
- **Problème.** Dans un modèle sans files d'attente, une MLU de 1,3 signifie que 30 % du débit du goulot
  serait perdu ou mis en file. Le modèle n'en tient pas compte : les liens en aval reçoivent quand même
  tout le flux.
- **Pourquoi.** Au-delà de 1, la MLU reste un bon indicateur de congestion, mais la « part de trafic
  au-delà de la capacité » doit être définie précisément, sinon elle compte le même trafic plusieurs
  fois.
- **Décision.** Débordement = `Σ_e max(0, load_e − c_e) / Σ demandes`. Cette borne supérieure est
  documentée comme telle, puisqu'un même flux peut déborder sur deux liens. On rapporte aussi la
  fraction de pas en surcharge (MLU > 1).
- **Où.** `metrics`, R§2 et R§6.

### 6. Liens orientés et capacités par sens
- **Problème.** En graphe non orienté, A→B et B→A partagent la capacité, ce qui est faux pour des liens
  full-duplex.
- **Décision.** `nx.DiGraph` avec deux arcs par lien physique, chacun ayant sa capacité. La forme B a un
  poids par arc, ce qui permet un routage asymétrique.
- **Où.** `topology`, R§2.

### 7. Choix des paires actives : seuls les « éléphants » sont pilotés
- **Problème.** Toutes les paires d'un réseau de 10 nœuds donnent 90 × 3 = 270 dimensions d'action,
  ce qui est trop pour un A2C en CPU. Or, avec un modèle de gravité, une minorité de paires porte la
  majorité du trafic.
- **Décision.** Les paires sont triées par demande moyenne de gravité, puis on retient les N plus
  grandes : N = 10 sur la topologie à 6 nœuds, N = 16 sur celle à 10 nœuds. Ensemble, elles portent la
  plus grande partie du volume. Le **reste du trafic** est un fond fixe routé sur le plus court chemin
  pour **toutes** les méthodes, LP compris. C'est la pratique des opérateurs, qui ne font du TE que sur
  les gros flux.
- **Où.** `paths`, `traffic`, `configs/topologies/*.yaml`, R§2.

### 8. Sélection des chemins : disjonction et allongement borné
- **Problème.** Les K plus courts chemins simples se chevauchent souvent sur le lien goulot. Avoir trois
  chemins qui passent par le même lien ne donne aucune liberté réelle. À l'inverse, des chemins très
  longs sont irréalistes (latence).
- **Décision.** Sélection gloutonne parmi les M premiers chemins de `shortest_simple_paths` :
  on minimise d'abord le chevauchement d'arcs avec les chemins déjà choisis, puis la longueur.
  L'allongement est limité à `sauts_min + 2`. On utilise un masque et du padding quand il y a moins de K
  chemins.
- **Où.** `paths`, tests, R§2.

### 9. Stabilité du routage (churn)
- **Problème.** Un routage qui oscille à chaque pas cause en pratique du réordonnancement de paquets et
  des mises à jour de tables. Une politique stochastique évaluée en mode stochastique oscille par
  construction.
- **Décision.** Métrique `‖Δsplits‖₁` moyenne par paire. On ajoute une pénalité optionnelle
  `−η ‖Δsplits‖₁` dans la récompense (ablation). C'est elle qui rend le problème réellement séquentiel
  (aspect 1).
- **Où.** `env` (option `churn_penalty`), `metrics`, ablation, R§6.

### 10. La forme B (poids des liens) est moins expressive et sa variante stricte n'est pas différentiable
- **Problème.** Des poids de liens partagés entre paires ne peuvent pas réaliser n'importe quel vecteur
  de parts. Le problème OSPF est NP-difficile (Fortz & Thorup). De plus, l'ECMP strict sur les chemins de
  coût minimal est constant par morceaux : la récompense a des plateaux, sans signal d'apprentissage.
- **Décision.** Pendant l'apprentissage : **softmin** des coûts de chemins avec température, comme dans
  Valadarsky et al. Pendant l'évaluation : on rapporte la version softmin **et** la version « OSPF/ECMP
  strict » des mêmes poids. On compare les dimensions d'action : P×K contre le nombre d'arcs.
- **Où.** `env` (`ActionMapper` A/B), R§2, R§6.

### 11. Concevoir une topologie « faite pour que le RL gagne » serait une critique légitime
- **Problème.** Le cahier des charges impose des capacités hétérogènes, sinon SP et ECMP sont presque
  optimaux. Mais un jury peut objecter que le scénario est construit pour avantager l'agent.
- **Décision.** On rapporte d'abord la **marge disponible** (gap ECMP − LP) par topologie et par charge.
  Le RL ne peut pas faire mieux que le LP clairvoyant. Les capacités de la topologie à 10 nœuds suivent
  un schéma de type réseau de recherche (cœur à haute capacité, quelques raccourcis à basse capacité),
  justifié dans le rapport.
- **Où.** `configs/topologies/`, premier tableau des résultats, R§2 et R§6.

---

## B. Point de vue « chercheur en RL »

### 12. Bruit de trafic i.i.d. : l'anticipation est impossible
- **Problème.** Avec un bruit indépendant d'un pas à l'autre, la demande passée n'aide à prédire que le
  profil diurne. L'avantage « anticipation » du RL est alors nul par construction.
- **Décision.** Bruit **AR(1) log-normal** (corrélation temporelle ρ ≈ 0,8), profil diurne connu via
  l'encodage de l'heure. Les pics durent plusieurs pas, donc ils restent visibles à t−1.
- **Où.** `traffic`, R§2.

### 13. Le retard d'un pas fixe une borne inférieure sur le temps de réaction
- **Problème.** En mode « demande passée », aucune méthode causale ne peut réagir au premier pas d'un
  pic soudain : le temps de réaction vaut au moins 1. Les méthodes statiques (SP, ECMP) ne « réagissent »
  jamais : leur temps de réaction est censuré.
- **Décision.** Définition précise : pour chaque pic, nombre de pas entre son début et le premier pas où
  `MLU_méthode ≤ (1 + x) · MLU_LP(t)`, avec x = 10 %. La valeur est plafonnée à la durée du pic. On
  rapporte la médiane et la fraction de pics « résorbés ». Seuls les pics qui augmentent réellement la
  MLU du LP sont comptés.
- **Où.** `metrics.reaction_time`, R§5.

### 14. Invariance par translation du softmax et saturation
- **Problème.** `softmax(a + c) = softmax(a)` : sur K logits, une direction est inutile. L'exploration
  gaussienne et le bonus d'entropie s'y dispersent. Une température trop forte, ou un écart-type initial
  trop grand, donne des parts tout-ou-rien et des gradients nuls.
- **Décision.** Les logits sont `τ · a` avec `a ∈ [−1, 1]` et τ = 3, soit un rapport maximal de e⁶ entre
  deux chemins. L'écart-type initial est petit (log-std = −0,5). Le softmax est masqué et stabilisé
  (on soustrait le maximum). L'invariance est documentée. On garde K logits par paire pour rester fidèle
  à l'énoncé et compatible avec SB3.
- **Où.** `env` (`ActionMapper`), tests de NaN, R§2.

### 15. Gaussienne bornée : correction tanh et entropie
- **Problème.** Couper (clip) une action gaussienne biaise le log-prob, puisque l'action exécutée n'est
  pas l'action échantillonnée. Avec tanh, il faut la correction `−Σ log(1 − tanh²(u))`, et l'entropie
  n'a plus de forme fermée.
- **Décision.** Squash tanh avec correction jacobienne (forme numériquement stable
  `2(log 2 − u − softplus(−2u))`). Le bonus d'entropie porte sur la gaussienne avant tanh, ce qui est
  une approximation documentée. Le log-std est appris, indépendant de l'état et borné dans [−5, 0,5].
- **Où.** `ac`, test unitaire du log-prob, R§4.

### 16. Troncature contre terminaison
- **Problème.** La fin de la journée (96 pas) est une limite de temps, pas un état terminal. Le réseau
  continue de fonctionner. Ne pas faire de bootstrap à la troncature biaise V (Pardo et al., 2018).
- **Décision.** `terminated=False` et `truncated=True` au pas 96. GAE fait un bootstrap avec V(s_T).
  Test dédié.
- **Où.** `env`, `ac`, `tests/`.

### 17. Normalisation des observations : gel à l'évaluation et pics hors distribution
- **Problème.** Des statistiques qui continuent d'être mises à jour pendant l'évaluation constituent une
  fuite d'information et rendent l'évaluation non reproductible. Avec `VecNormalize`, oublier de
  sauvegarder ou recharger les statistiques est l'erreur la plus fréquente. En test OOD, des pics plus
  forts donnent des observations hors de la plage d'entraînement.
- **Décision.** Les demandes sont normalisées par une constante fixée sur l'entraînement. La normalisation
  courante est **gelée** à l'évaluation, sauvegardée avec le modèle, et les observations sont clippées
  à ±10. Pour SB3, la normalisation de la récompense est active seulement à l'entraînement.
- **Où.** `ac`, `sb3`, `eval`.

### 18. Entraîner une politique par niveau de charge, ou une seule ?
- **Problème.** Un agent par case de la grille (4 charges × 2 régimes de pics) multiplie le coût par 8
  et fabrique des spécialistes irréalistes : un opérateur déploie une seule politique.
- **Décision.** Une politique par (topologie, forme d'action, algorithme, seed), entraînée sur un
  **mélange** des charges et des régimes de pics tirés à chaque épisode. La charge est observable à
  travers les demandes. Elle est évaluée séparément sur chacune des 8 cases.
- **Où.** `traffic.ScenarioSampler`, R§5.

### 19. Équité du budget : pas d'environnement, mises à jour ou temps de calcul
- **Problème.** À budget égal en pas d'environnement, SAC et TD3 font environ une mise à jour par pas,
  contre beaucoup moins pour A2C. À temps égal, le classement peut s'inverser.
- **Décision.** Budget principal **identique en pas d'environnement** (comme le demande le cahier des
  charges). On rapporte aussi le temps CPU et le nombre de mises à jour de gradient.
- **Où.** `configs/`, tableau des hyperparamètres, R§4 et R§5.

### 20. Sélection du modèle : une règle unique, uniquement sur la validation
- **Problème.** Choisir le meilleur checkpoint, ou le meilleur seed, sur le test est la forme la plus
  courante de cherry-picking.
- **Décision.** Évaluation périodique sur 10 jours de validation. La règle est « meilleur checkpoint sur
  la validation » pour **tous** les algorithmes, toujours appliquée. Le modèle final est rapporté en
  annexe. Toutes les seeds sont rapportées.
- **Où.** `scripts/train.py`, R§5.

### 21. Évaluation déterministe et stochastique
- **Décision.** Le mode déterministe utilise `tanh(μ)`, c'est le résultat principal. Le mode stochastique
  est rapporté à côté, avec sa stabilité de routage, qui est mécaniquement moins bonne.
- **Où.** `eval`, R§5.

---

## C. Point de vue « correcteur exigeant »

### 22. Avec 5 seeds, un test de Wilcoxon sur les seeds ne peut pas être significatif
- **Problème.** Avec n = 5 paires, la p-valeur bilatérale minimale d'un Wilcoxon apparié est
  2/2⁵ = 0,0625, donc toujours supérieure à 0,05. Un test sur les seeds réfuterait H1 mécaniquement.
- **Décision.** L'unité statistique est le **jour de test** (n = 30 jours appariés). Pour chaque jour, on
  prend la MLU moyenne de l'agent, moyennée sur les 5 seeds, et celle de l'ECMP. On ajoute un critère de
  robustesse annoncé à l'avance : chacune des 5 seeds doit battre l'ECMP en moyenne. Les IC 95 % sont
  obtenus par bootstrap hiérarchique (rééchantillonnage des seeds puis des jours). La correction de Holm
  s'applique sur la famille des comparaisons annoncées.
- **Où.** `metrics.stats`, R§5 et R§6.

### 23. Une MLU moyenne sur la journée dilue l'effet
- **Problème.** La nuit, toutes les méthodes ont une MLU faible et proche. La moyenne sur 96 pas écrase
  les différences des heures de pointe, qui sont celles qui comptent.
- **Décision.** La métrique principale reste la MLU moyenne (comme dans l'énoncé). On rapporte aussi le
  p95 et la MLU moyenne sur les heures de pointe.
- **Où.** `metrics`, R§5.

### 24. Calibration de la charge sans fuite, et sens précis de « charge 0,7 »
- **Problème.** « La MLU de l'ECMP vaut 0,7 » est ambigu : en moyenne, au pic, sur quelles données ?
  Calibrer sur le test serait une fuite.
- **Décision.** Le facteur d'échelle est tel que la **MLU moyenne de l'ECMP sur les jours
  d'entraînement sans pic** vaut la cible. Il est calculé une fois, sauvegardé dans un fichier, et
  réutilisé tel quel en validation et en test. Effet de plafond : à 0,4, la marge disponible est faible.
  À 1,1, même le LP peut dépasser 1. Ces deux effets sont attendus et commentés.
- **Où.** `traffic.calibrate`, `results/calibration.csv`, R§5.

### 25. Les méthodes doivent être évaluées sur exactement les mêmes scénarios
- **Décision.** Les scénarios de validation, de test et OOD sont **précalculés et figés** dans des fichiers
  `.npz` (demandes, pics, seeds). Toutes les méthodes lisent ces mêmes tableaux.
- **Où.** `traffic`, `eval`, test de déterminisme.

### 26. Ne jamais prétendre battre l'oracle
- **Décision.** Le rapport présente le LP clairvoyant comme une **borne**. Si l'agent est en dessous
  (bug d'évaluation) ou s'il n'apporte rien face à LP(t−1), on le dit dans « Cas d'échec ». Le mérite
  pratique du RL est mesuré : temps d'inférence contre temps de résolution du LP.
- **Où.** R§6.

### 27. Temps d'inférence et temps du LP mesurés de façon comparable
- **Problème.** Comparer un LP résolu par lots à une inférence PyTorch avec l'overhead Python n'est pas
  équitable, ni dans un sens ni dans l'autre.
- **Décision.** Une décision à la fois, un seul thread, après échauffement, sur 1 000 décisions : médiane
  et p95. Les deux mesures incluent la construction des entrées. On mentionne que, sur ces petites
  topologies, le LP reste rapide (quelques ms). L'argument de vitesse vaut à grande échelle, comme
  le montre Teal, et on le dit sans l'exagérer.
- **Où.** `scripts/evaluate.py`, R§6.

---

## D. Point de vue « ingénieur logiciel »

### 28. Déterminisme réel en CPU
- **Problème.** `torch` multi-thread n'est pas toujours déterministe. Un `np.random` global partagé
  entre l'environnement et l'agent rend les runs dépendants de l'ordre des appels.
- **Décision.** `torch.set_num_threads(1)` par run, et on parallélise **entre** les runs avec plusieurs
  processus. `torch.use_deterministic_algorithms(True)`. Des `np.random.Generator` dédiés pour
  l'environnement, l'agent et les scénarios. On teste que deux runs avec la même seed donnent les mêmes
  chiffres.
- **Où.** `utils.set_global_seed`, `tests/`.

### 29. Performance CPU : environnement vectorisé « maison »
- **Problème.** `DummyVecEnv` et l'API Gymnasium coûtent environ 10 à 30 µs par pas, ce qui domine pour
  A2C. Calculer la charge par boucle Python sur les chemins est lent.
- **Décision.** Charge = produit matriciel unique `A_pathᵀ (d ⊙ x)`, avec une matrice d'incidence
  précalculée. L'environnement Gymnasium simple est utilisé pour SB3 et `check_env`. Une version
  vectorisée par lots en NumPy, de même logique et testée pour son équivalence, sert à l'A2C maison.
- **Où.** `env`, `tests/test_env.py`.

### 30. Traçabilité de chaque run
- **Décision.** Chaque run écrit `runs/<id>/meta.json` avec la config complète, la seed, le hash Git, le
  temps CPU, les versions des paquets et la machine. Les CSV agrégés de `results/` citent l'identifiant
  du run.
- **Où.** `utils`, `scripts/train.py`.

### 31. Les figures ne dépendent que des CSV
- **Décision.** `make_figures.py` ne charge aucun modèle et n'entraîne rien. Les données de séries
  temporelles nécessaires aux figures (une journée type) sont exportées en CSV par `evaluate.py`.
- **Où.** `scripts/make_figures.py`.

---

## Bibliographie (références vérifiées)

- Fortz, B. & Thorup, M. (2000). *Internet traffic engineering by optimizing OSPF weights*. IEEE INFOCOM.
- Applegate, D. & Cohen, E. (2003). *Making intra-domain routing robust to changing and uncertain traffic
  demands*. ACM SIGCOMM.
- Kandula, S., Katabi, D., Davie, B. & Charny, A. (2005). *Walking the tightrope: responsive yet stable
  traffic engineering* (TeXCP). ACM SIGCOMM.
- Roughan, M. (2005). *Simplifying the synthesis of Internet traffic matrices*. ACM SIGCOMM CCR.
- Hopps, C. (2000). *Analysis of an Equal-Cost Multi-Path Algorithm*. RFC 2992.
- Valadarsky, A., Schapira, M., Shahaf, D. & Tamar, A. (2017). *Learning to Route*. ACM HotNets.
- Xu, Z. et al. (2018). *Experience-driven Networking: A Deep Reinforcement Learning based Approach*.
  IEEE INFOCOM.
- Xu, Z., Yan, F. Y., Singh, R., Chiu, J. T., Rush, A. M. & Yu, M. (2023). *Teal: Learning-Accelerated
  Optimization of WAN Traffic Engineering*. ACM SIGCOMM.
- Gui, F. et al. (2024). *RedTE: Mitigating Subsecond Traffic Bursts with Real-time and Distributed
  Traffic Engineering*. ACM SIGCOMM.
- Mnih, V. et al. (2016). *Asynchronous Methods for Deep Reinforcement Learning*. ICML.
- Schulman, J. et al. (2016). *High-Dimensional Continuous Control Using Generalized Advantage
  Estimation*. ICLR.
- Haarnoja, T. et al. (2018). *Soft Actor-Critic*. ICML.
- Fujimoto, S., van Hoof, H. & Meger, D. (2018). *Addressing Function Approximation Error in Actor-Critic
  Methods* (TD3). ICML.
- Pardo, F., Tavakoli, A., Levdik, V. & Kormushev, P. (2018). *Time Limits in Reinforcement Learning*. ICML.
- Henderson, P. et al. (2018). *Deep Reinforcement Learning that Matters*. AAAI.
- Agarwal, R. et al. (2021). *Deep Reinforcement Learning at the Edge of the Statistical Precipice*.
  NeurIPS.
- Andrychowicz, M. et al. (2021). *What Matters for On-Policy Deep Actor-Critic Methods? A Large-Scale
  Study*. ICLR.
- Raffin, A. et al. (2021). *Stable-Baselines3: Reliable Reinforcement Learning Implementations*. JMLR.
