# Script de la soutenance

Texte oral qui accompagne les slides (`main.typ` / `main-latex.tex`), slide par slide.
Durée visée : environ 18 minutes (24 slides, dont 6 slides de plan ou de chapitre très courtes).
Les chiffres sont ceux du rapport ; ils viennent des CSV de `results/csv/`.

Répartition indicative :

| Partie | Slides | Durée |
|---|---|---|
| Ouverture et introduction | 1 à 5 | 2 min |
| Méthodes | 6 à 11 | 5 min |
| Résultats | 12 à 19 | 7 min |
| Discussion | 20 et 21 | 2 min |
| Conclusion | 22 à 24 | 2 min |

---

## 1. Titre (20 s)

Bonjour. Nous présentons le sujet 8 du module IA : répartir le trafic d'un réseau avec des actions
continues. Le travail a été mené par six étudiants, sous l'encadrement du Dr. MEZIANI Lila.

## 2. Plan (15 s)

Nous commençons par le problème et nos hypothèses. Nous présentons ensuite la modélisation et
l'agent, puis les résultats. Nous terminons par une discussion des échecs et une conclusion.

## 3. Introduction (5 s)

Commençons par le problème.

## 4. Le problème : répartir une demande (40 s)

Entre une source S et une destination D, il existe souvent plusieurs chemins. L'opérateur peut
répartir le trafic : ici 60 % sur le premier chemin, 30 % sur le deuxième, 10 % sur le troisième.
Toutes les 15 minutes, l'agent choisit ces parts. L'objectif est de minimiser la MLU, c'est-à-dire
l'utilisation du lien le plus chargé. Une MLU basse laisse de la marge pour absorber les pics.

## 5. Question et hypothèses (45 s)

La question du sujet est la suivante : un Acteur-Critique continu répartit-il mieux qu'une règle
fixe ? Nous l'avons traduite en deux hypothèses chiffrées, écrites avant les expériences.
H1 : l'agent fait au moins 10 % mieux que l'ECMP, qui répartit le trafic à parts égales sur les trois
chemins. H2, plus exigeante : l'agent fait mieux qu'un LP statique, c'est-à-dire la répartition
optimale pour la matrice moyenne, figée toute la journée. Battre H2 montrerait que l'agent s'adapte
vraiment à l'état du réseau. Les deux sont testées par un test de Wilcoxon apparié sur 30 jours de
test, avec correction de Holm.

## 6. Méthodes (5 s)

Voyons maintenant comment nous avons modélisé le problème.

## 7. Boucle de décision (50 s)

Le trafic suit un profil diurne, avec des pics soudains. Le réseau calcule la charge de chaque lien
à partir des parts choisies. On en déduit la MLU, dont l'opposé est la récompense. L'agent observe la
demande et l'utilisation des liens au pas précédent, ainsi que l'heure, et choisit les nouvelles parts.
Point important : l'agent ne connaît pas la demande courante. C'est la situation réelle d'un
opérateur, qui mesure le trafic sur l'intervalle écoulé. Une journée compte 96 pas.

## 8. Deux réseaux à capacités hétérogènes (40 s)

Nous utilisons deux topologies : toy6, avec 6 nœuds, et abilene10, avec 10 nœuds, inspirée du réseau
Abilene. Les capacités sont volontairement hétérogènes : le plus court chemin traverse des liens
faibles. Sans cela, une règle simple serait déjà presque optimale et il n'y aurait rien à apprendre.
Chaque paire dispose de 3 chemins ; nous testons 4 niveaux de charge, sur 30 jours de test par case.

## 9. Deux formes d'action (50 s)

Nous comparons deux façons d'agir. Forme A : l'agent donne directement une valeur par chemin,
transformée en parts par un softmax. C'est la forme la plus expressive. Forme B : l'agent donne un
poids par lien ; les parts suivent un softmin sur le coût des chemins. Elle a deux fois moins de
dimensions, et ses poids peuvent être déployés dans un protocole standard comme OSPF.

## 10. Acteur-Critique gaussien (50 s)

L'agent est codé par le groupe en PyTorch. L'acteur produit une gaussienne ; l'action tirée est
écrasée par une tangente hyperbolique pour rester bornée. Le critique estime la valeur de l'état,
d'où l'on tire un avantage par GAE. Cet avantage pondère la log-probabilité de l'action : on renforce
les actions meilleures que prévu. Nous comparons cet agent à deux algorithmes de référence, SAC et
TD3, avec le même budget de 150 000 pas.

## 11. Protocole expérimental (45 s)

Chaque agent est entraîné avec 5 seeds. Le meilleur modèle est choisi sur la validation ; le test
n'est jamais utilisé pour choisir. On teste ensuite sur 30 jours par charge, puis on compare avec un
test de Wilcoxon et une correction de Holm. Les références sans apprentissage sont l'ECMP, le LP
statique, le LP(t − 1), qui applique l'optimum du pas précédent, et le LP oracle, qui connaît la
demande courante : c'est une borne inférieure.

## 12. Résultats (5 s)

Passons aux résultats.

## 13. Vue d'ensemble selon la charge (45 s)

Ce graphique donne la MLU selon la charge, pour les deux réseaux. Les agents se placent toujours
entre l'ECMP, en haut, et les LP, en bas. En bas du graphique, on voit que l'écart à l'oracle reste
presque constant quand la charge augmente : environ +22 % sur abilene10 et +45 % sur toy6 pour l'AC.

## 14. Abilene, charge 0,9 (45 s)

Zoom sur abilene10, à la charge 0,9. L'ECMP est à 0,939. L'AC descend à 0,537, mais le LP statique
fait 0,489, le LP(t − 1) 0,465 et l'oracle 0,438. SAC fait un peu mieux que l'AC. Un AC entraîné
plus longtemps, 2 millions de pas, atteint 0,478 : le niveau du LP statique. Message : l'AC bat
l'ECMP, pas les LP.

## 15. Verdict des hypothèses (45 s)

H1 est soutenue : l'AC réduit la MLU d'environ 42 % par rapport à l'ECMP, dans les six cases et
pour chacune des 5 seeds, avec une p-valeur de 5,6 × 10⁻⁹ après correction. H2 est rejetée : l'AC
reste 10 à 25 % au-dessus du LP statique, et aucune seed ne le bat. Le gain vient donc d'une bonne
répartition moyenne, pas d'une adaptation à l'état du réseau.

## 16. Une politique presque fixe (50 s)

Ce graphique montre les parts sur une paire touchée par un pic. L'AC garde plus de 96 % du trafic
sur un seul chemin toute la journée, alors que SAC et l'oracle redistribuent en continu. L'AC ne
résorbe que 10 % des pics, contre 100 % pour le LP(t − 1), et il change son routage environ 6 fois
moins. L'agent a appris une bonne répartition fixe, sans exploiter son observation.

## 17. Forme A ou forme B ? (35 s)

Sur abilene10, la forme A l'emporte pour tous les algorithmes. Sur toy6, les deux formes sont
proches pour l'AC. Les poids appris en forme B restent intéressants : appliqués en OSPF strict, ils
ne perdent que 1 à 4 %.

## 18. Coût : l'AC est rapide (35 s)

L'AC s'entraîne en 23 secondes de calcul, contre 1 764 pour SAC, soit 77 fois moins. En décision,
il répond en 0,04 milliseconde, environ 90 fois plus vite que le LP. Mais sur nos réseaux, le LP ne
prend que 3 millisecondes, ce qui reste négligeable devant un pas de 15 minutes.

## 19. Robustesse hors distribution (40 s)

Nous avons testé les agents, sans réentraînement, sur une autre matrice de trafic avec des pics plus
forts. Sur abilene10, l'écart de l'AC à l'oracle passe de +22 % à +69 %. SAC résiste mieux et reste
au niveau du LP statique. Les méthodes qui ré-optimisent restent proches de l'oracle.

## 20. Discussion (5 s)

Essayons de comprendre cet échec.

## 21. Pourquoi l'agent ignore l'état (1 min)

Trois causes sont cohérentes avec nos mesures. Un : le signal d'apprentissage est bruité. La MLU
dépend surtout de la demande, peu de l'action ; d'ailleurs, ignorer le futur avec γ = 0 améliore
légèrement le résultat. Deux : l'exploration est globale, avec un même écart-type pour 36 à 72
dimensions ; l'agent apprend d'abord la direction moyenne. Trois : le softmax sature. En le
corrigeant, on ne gagne que 1,5 à 5,5 %. Au fond, le problème est presque myope : un LP réactif
suffit.

## 22. Conclusion (5 s)

Pour conclure.

## 23. Conclusion et perspectives (50 s)

Ce que nous retenons : l'Acteur-Critique réduit la MLU de 42 % par rapport à l'ECMP, ce qui répond
positivement à la question du sujet. Mais sa répartition est fixe, pas adaptative, et il reste battu
par les LP, même s'il est beaucoup plus rapide. Trois perspectives : une exploration qui dépend de
l'état, des modèles sur graphes pour mieux généraliser, et des réseaux assez grands pour que le LP
devienne vraiment trop lent.

## 24. Merci (10 s)

Merci de votre attention. Nous sommes prêts à répondre à vos questions.
