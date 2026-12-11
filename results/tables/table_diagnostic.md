### Diagnostic post-hoc : température du softmax de l'AC (τ = 3 contre τ = 1)

| Topologie   | Méthode             |   MLU moy. |   Part du chemin principal |   Churn ‖Δx‖₁ |
|:------------|:--------------------|-----------:|---------------------------:|--------------:|
| toy6        | AC-parts            |      0.548 |                      0.83  |        0.0578 |
| toy6        | AC-parts[tau1]      |      0.533 |                      0.63  |        0.0118 |
| toy6        | AC-parts[long]      |      0.493 |                      0.827 |        0.0192 |
| toy6        | AC-parts[tau1_long] |      0.466 |                      0.631 |        0.0058 |
| toy6        | SAC-parts           |      0.505 |                      0.82  |        0.1538 |
| toy6        | LP-static           |      0.446 |                      0.837 |        0      |
| toy6        | LP(t-1)             |      0.416 |                      0.876 |        0.2307 |
| toy6        | LP-oracle           |      0.376 |                      0.876 |        0.2308 |
| abilene10   | AC-parts            |      0.537 |                      0.855 |        0.0303 |
| abilene10   | AC-parts[tau1]      |      0.527 |                      0.633 |        0.0159 |
| abilene10   | AC-parts[long]      |      0.48  |                      0.78  |        0.0421 |
| abilene10   | AC-parts[tau1_long] |      0.473 |                      0.643 |        0.0169 |
| abilene10   | SAC-parts           |      0.513 |                      0.781 |        0.1447 |
| abilene10   | LP-static           |      0.488 |                      0.89  |        0      |
| abilene10   | LP(t-1)             |      0.466 |                      0.915 |        0.1566 |
| abilene10   | LP-oracle           |      0.438 |                      0.915 |        0.1565 |

Expérience ajoutée après observation des résultats (exploratoire, non pré-enregistrée). Test, avec pics, charges 0,7 à 1,1 ; 5 seeds. « Part du chemin principal » : moyenne de max_k x_pk (1 = un seul chemin).
