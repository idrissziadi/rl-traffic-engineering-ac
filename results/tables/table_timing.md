### Temps de calcul d'une décision de routage (1 thread)

| Topologie   | Méthode             |   médiane (ms) |   p95 (ms) |
|:------------|:--------------------|---------------:|-----------:|
| toy6        | LP (1 étape)        |          1.474 |      1.989 |
| toy6        | LP (2 étapes)       |          3.127 |      4.208 |
| abilene10   | LP (1 étape)        |          1.674 |      1.978 |
| abilene10   | LP (2 étapes)       |          3.329 |      3.949 |
| abilene10   | inférence AC-parts  |          0.038 |      0.108 |
| abilene10   | inférence AC-poids  |          0.042 |      0.095 |
| abilene10   | inférence SAC-parts |          0.159 |      0.368 |
| abilene10   | inférence SAC-poids |          0.172 |      0.372 |
| abilene10   | inférence TD3-parts |          0.119 |      0.269 |
| abilene10   | inférence TD3-poids |          0.122 |      0.273 |
| toy6        | inférence AC-parts  |          0.036 |      0.063 |
| toy6        | inférence AC-poids  |          0.041 |      0.076 |
| toy6        | inférence SAC-parts |          0.159 |      0.341 |
| toy6        | inférence SAC-poids |          0.159 |      0.365 |
| toy6        | inférence TD3-parts |          0.113 |      0.274 |
| toy6        | inférence TD3-poids |          0.121 |      0.296 |

Inférence : normalisation + réseau + transformation en parts ; LP : construction + résolution HiGHS.
