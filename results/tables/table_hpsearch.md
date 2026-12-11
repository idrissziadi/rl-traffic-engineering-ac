### Recherche d'hyperparamètres (validation, toy6, seeds 100-101)

| Algo   | Réglage                |   MLU val. moyenne |   écart-type |
|:-------|:-----------------------|-------------------:|-------------:|
| ac     | lr1e-3_ent0_std-0.5    |             0.4272 |       0.0011 |
| ac     | lr3e-4_ent0_std-0.5    |             0.4391 |       0.039  |
| ac     | lr1e-3_ent0_std-1      |             0.4412 |       0.0133 |
| ac     | lr1e-3_ent1e-3_std-0.5 |             0.4415 |       0.0176 |
| ac     | lr3e-4_ent0_std-1      |             0.4495 |       0.0048 |
| ac     | lr3e-4_ent1e-3_std-0.5 |             0.4532 |       0.0199 |
| sac    | lr1e-3                 |             0.4344 |       0.0005 |
| sac    | lr3e-4                 |             0.4537 |       0.0093 |
| td3    | lr1e-3                 |             0.5162 |       0.0146 |
| td3    | lr3e-4                 |             0.5216 |       0.0283 |

AC : 150 000 pas ; SAC/TD3 : 50 000 pas. Réglage retenu : le meilleur.
