# Hypothèses et protocole figés avant les expériences finales

Ce document est commité **avant** le lancement de la grille finale (`configs/experiments/main.yaml`) et
n'est plus modifié ensuite. Toute analyse qui n'y figure pas est qualifiée d'**exploratoire** dans le
rapport.

## Données et méthode évaluée
- Scénarios de **test** figés : 30 jours par case (charge ∈ {0,4 ; 0,7 ; 0,9 ; 1,1}) × (sans pic, avec
  pics), seeds disjointes de l'entraînement et de la validation.
- Mode d'information principal : `previous`. L'agent décide le pas t en connaissant la demande et
  l'utilisation des liens du pas t−1.
- Méthode testée : **AC-parts**, c'est-à-dire l'Acteur-Critique gaussien codé par le groupe, en forme
  d'action A (parts par chemin). Budget : 150 000 pas d'environnement. On retient le checkpoint qui a la
  meilleure MLU sur la validation et on l'évalue en mode déterministe (`tanh(μ)`). Seeds 0 à 4, toutes
  rapportées.
- Valeur d'un jour : la MLU moyenne sur les 96 pas. Pour l'agent, on prend la moyenne sur les 5 seeds,
  jour par jour (appariement sur les mêmes jours).

## H1 — hypothèse principale (confirmatoire)
> Sur les deux topologies (`toy6`, `abilene10`), pour les cases **avec pics** et de charge
> **0,7, 0,9 et 1,1**, AC-parts obtient une MLU moyenne **au moins 10 % plus basse** que l'ECMP-K
> (répartition égale sur les K chemins candidats).

- **Test** : Wilcoxon signé apparié, unilatéral, sur les 30 jours de test de la case. On compare
  `x_d = MLU_AC(d)` et `y_d = 0,9 × MLU_ECMP-K(d)` ; H1 : `x < y`. Six tests (2 topologies × 3 charges),
  **correction de Holm**, α = 0,05.
- **Critère de robustesse** (annoncé à l'avance) : dans chaque case, la MLU moyenne de **chacune** des
  5 seeds est inférieure à celle de l'ECMP-K.
- **H1 est validée** si les 6 p-valeurs corrigées sont < 0,05 et si le critère de robustesse tient.
  Sinon, H1 est rejetée pour les cases en échec, et le rapport le dit case par case.
- **H0** : pas de réduction significative d'au moins 10 % par rapport à l'ECMP-K.
- Pourquoi les jours et pas les seeds : un Wilcoxon sur 5 seeds ne peut pas descendre sous
  p = 0,0625 en bilatéral (voir `hidden_aspects.md`, point 22).

## H2 — valeur de l'adaptation (secondaire, confirmatoire)
Cette hypothèse a été formulée après avoir vu **uniquement les résultats des références** sur le test
(`results/csv/days_baselines.csv`, des méthodes déterministes et sans apprentissage), et avant tout
résultat d'agent sur le test. Ces résultats montrent qu'un LP statique sur la matrice moyenne capture
déjà la plus grande partie du gain par rapport à l'ECMP. Battre l'ECMP ne prouve donc pas que l'agent
*s'adapte*.

> Dans les mêmes 6 cases, AC-parts obtient une MLU moyenne plus basse que **LP-statique** (LP résolu une
> fois sur la matrice de trafic moyenne nominale, puis figé).

- Même test : Wilcoxon unilatéral apparié sur les jours, sans marge, Holm sur 6 tests, α = 0,05.

## Analyses exploratoires (non confirmatoires)
- AC-parts face à LP(t−1) et Glouton(t−1), des références causales et adaptatives ; écart au LP oracle.
- SAC et TD3 face à AC, à budget égal en pas, puis AC-long à temps CPU comparable (2 M pas).
- Forme A (parts) face à la forme B (poids des liens, en softmin et en OSPF/ECMP strict).
- Métriques secondaires : débordement, temps de réaction aux pics, p95, heures de pointe, stabilité.
- Ablations sur `abilene10` : γ = 0, sans utilisation précédente, demande courante, récompense lissée,
  pénalité de changement de routage.
- Test hors distribution (autre matrice de gravité, pics plus forts) et panne de lien.
