### Panne d'un lien à l'évaluation (test, charges 0,7 et 0,9, avec pics)

| Topologie   | Lien en panne   | Méthode     |   MLU | gap LP (réseau dégradé)   |
|:------------|:----------------|:------------|------:|:--------------------------|
| abilene10   | LOSA-DNVR       | SP          | 0.542 | +38.8 %                   |
| abilene10   | LOSA-DNVR       | ECMP-K      | 0.447 | +14.5 %                   |
| abilene10   | LOSA-DNVR       | OSPF-InvCap | 0.579 | +48.4 %                   |
| abilene10   | LOSA-DNVR       | LP-static   | 0.459 | +17.4 %                   |
| abilene10   | LOSA-DNVR       | LP(t-1)     | 0.415 | +6.3 %                    |
| abilene10   | LOSA-DNVR       | LP-oracle   | 0.39  | +0.0 %                    |
| abilene10   | LOSA-DNVR       | AC-parts    | 0.5   | +28.1 %                   |
| abilene10   | LOSA-DNVR       | AC-poids    | 0.517 | +32.6 %                   |
| abilene10   | LOSA-DNVR       | SAC-parts   | 0.477 | +22.3 %                   |
| abilene10   | LOSA-DNVR       | SAC-poids   | 0.515 | +32.0 %                   |
| abilene10   | LOSA-DNVR       | TD3-parts   | 0.5   | +28.4 %                   |
| abilene10   | LOSA-DNVR       | TD3-poids   | 0.546 | +39.9 %                   |
| toy6        | B-E             | SP          | 0.53  | +39.7 %                   |
| toy6        | B-E             | ECMP-K      | 0.932 | +145.4 %                  |
| toy6        | B-E             | OSPF-InvCap | 0.578 | +52.2 %                   |
| toy6        | B-E             | LP-static   | 0.453 | +19.4 %                   |
| toy6        | B-E             | LP(t-1)     | 0.413 | +8.8 %                    |
| toy6        | B-E             | LP-oracle   | 0.38  | +0.0 %                    |
| toy6        | B-E             | AC-parts    | 0.582 | +53.4 %                   |
| toy6        | B-E             | AC-poids    | 0.48  | +26.2 %                   |
| toy6        | B-E             | SAC-parts   | 0.471 | +23.9 %                   |
| toy6        | B-E             | SAC-poids   | 0.499 | +31.3 %                   |
| toy6        | B-E             | TD3-parts   | 0.5   | +31.8 %                   |
| toy6        | B-E             | TD3-poids   | 0.502 | +32.2 %                   |

Lien choisi par une règle fixe (le plus utilisé par l'ECMP-K à 0,7). Pas de réentraînement ; les chemins coupés sont masqués.
