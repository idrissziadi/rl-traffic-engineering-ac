### Formes d'action et modes d'évaluation (test, avec pics, charges 0,7 à 1,1)

| Topologie   | Algo    | Forme     |   MLU déterministe |   churn déterministe |   MLU stochastique |   churn stochastique |   MLU OSPF strict |   churn OSPF strict |
|:------------|:--------|:----------|-------------------:|---------------------:|-------------------:|---------------------:|------------------:|--------------------:|
| abilene10   | AC-long | A (parts) |              0.48  |               0.0421 |            nan     |             nan      |           nan     |            nan      |
| abilene10   | AC      | A (parts) |              0.537 |               0.0303 |              0.562 |               0.2248 |           nan     |            nan      |
| abilene10   | AC-long | B (poids) |              0.517 |               0.0179 |            nan     |             nan      |           nan     |            nan      |
| abilene10   | AC      | B (poids) |              0.572 |               0.0315 |              0.609 |               0.2018 |             0.595 |              0.0584 |
| abilene10   | SAC     | A (parts) |              0.513 |               0.1447 |              0.522 |               0.307  |           nan     |            nan      |
| abilene10   | SAC     | B (poids) |              0.574 |               0.0972 |              0.582 |               0.1896 |             0.59  |              0.1005 |
| abilene10   | TD3     | A (parts) |              0.557 |               0.1024 |              0.557 |               0.1024 |           nan     |            nan      |
| abilene10   | TD3     | B (poids) |              0.614 |               0.0978 |              0.614 |               0.0978 |             0.634 |              0.1018 |
| toy6        | AC-long | A (parts) |              0.493 |               0.0192 |            nan     |             nan      |           nan     |            nan      |
| toy6        | AC      | A (parts) |              0.548 |               0.0578 |              0.57  |               0.2362 |           nan     |            nan      |
| toy6        | AC-long | B (poids) |              0.506 |               0.0152 |            nan     |             nan      |           nan     |            nan      |
| toy6        | AC      | B (poids) |              0.537 |               0.0135 |              0.548 |               0.1344 |             0.544 |              0.0251 |
| toy6        | SAC     | A (parts) |              0.505 |               0.1538 |              0.511 |               0.2878 |           nan     |            nan      |
| toy6        | SAC     | B (poids) |              0.551 |               0.1092 |              0.556 |               0.2039 |             0.557 |              0.1145 |
| toy6        | TD3     | A (parts) |              0.548 |               0.143  |              0.548 |               0.143  |           nan     |            nan      |
| toy6        | TD3     | B (poids) |              0.571 |               0.1256 |              0.571 |               0.1256 |             0.579 |              0.1195 |

Moyenne sur 5 seeds et 90 jours. « OSPF strict » : mêmes poids appris, trafic réparti également entre les chemins de coût minimal.
