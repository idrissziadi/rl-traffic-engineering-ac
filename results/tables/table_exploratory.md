### Comparaisons exploratoires (test, avec pics)

| Comparaison                | Topologie   |   Charge |   MLU A |   MLU B | Écart A/B   |   p (unilatéral) |   p Holm |
|:---------------------------|:------------|---------:|--------:|--------:|:------------|-----------------:|---------:|
| AC-parts < LP(t-1)         | toy6        |      0.7 |  0.4209 |  0.3213 | +31.0 %     |         1        | 1        |
| AC-parts < LP(t-1)         | toy6        |      0.9 |  0.5503 |  0.4207 | +30.8 %     |         1        | 1        |
| AC-parts < LP(t-1)         | toy6        |      1.1 |  0.673  |  0.5072 | +32.7 %     |         1        | 1        |
| AC-parts < LP(t-1)         | abilene10   |      0.7 |  0.4185 |  0.3653 | +14.6 %     |         1        | 1        |
| AC-parts < LP(t-1)         | abilene10   |      0.9 |  0.5371 |  0.4651 | +15.5 %     |         1        | 1        |
| AC-parts < LP(t-1)         | abilene10   |      1.1 |  0.655  |  0.5689 | +15.1 %     |         1        | 1        |
| AC-parts < Greedy(t-1)     | toy6        |      0.7 |  0.4209 |  0.3181 | +32.3 %     |         1        | 1        |
| AC-parts < Greedy(t-1)     | toy6        |      0.9 |  0.5503 |  0.4179 | +31.7 %     |         1        | 1        |
| AC-parts < Greedy(t-1)     | toy6        |      1.1 |  0.673  |  0.5024 | +34.0 %     |         1        | 1        |
| AC-parts < Greedy(t-1)     | abilene10   |      0.7 |  0.4185 |  0.3531 | +18.5 %     |         1        | 1        |
| AC-parts < Greedy(t-1)     | abilene10   |      0.9 |  0.5371 |  0.4502 | +19.3 %     |         1        | 1        |
| AC-parts < Greedy(t-1)     | abilene10   |      1.1 |  0.655  |  0.5508 | +18.9 %     |         1        | 1        |
| AC-parts[long] < LP-static | toy6        |      0.7 |  0.3795 |  0.3425 | +10.8 %     |         1        | 1        |
| AC-parts[long] < LP-static | toy6        |      0.9 |  0.4998 |  0.4545 | +10.0 %     |         1        | 1        |
| AC-parts[long] < LP-static | toy6        |      1.1 |  0.6005 |  0.5396 | +11.3 %     |         1        | 1        |
| AC-parts[long] < LP-static | abilene10   |      0.7 |  0.3787 |  0.3816 | -0.8 %      |         0.131    | 1        |
| AC-parts[long] < LP-static | abilene10   |      0.9 |  0.4778 |  0.4893 | -2.3 %      |         0.0117   | 0.445    |
| AC-parts[long] < LP-static | abilene10   |      1.1 |  0.5834 |  0.593  | -1.6 %      |         0.00465  | 0.181    |
| AC-parts[long] < LP(t-1)   | toy6        |      0.7 |  0.3795 |  0.3213 | +18.1 %     |         1        | 1        |
| AC-parts[long] < LP(t-1)   | toy6        |      0.9 |  0.4998 |  0.4207 | +18.8 %     |         1        | 1        |
| AC-parts[long] < LP(t-1)   | toy6        |      1.1 |  0.6005 |  0.5072 | +18.4 %     |         1        | 1        |
| AC-parts[long] < LP(t-1)   | abilene10   |      0.7 |  0.3787 |  0.3653 | +3.7 %      |         1        | 1        |
| AC-parts[long] < LP(t-1)   | abilene10   |      0.9 |  0.4778 |  0.4651 | +2.7 %      |         1        | 1        |
| AC-parts[long] < LP(t-1)   | abilene10   |      1.1 |  0.5834 |  0.5689 | +2.5 %      |         1        | 1        |
| SAC-parts < AC-parts       | toy6        |      0.7 |  0.3929 |  0.4209 | -6.6 %      |         9.31e-10 | 4.47e-08 |
| SAC-parts < AC-parts       | toy6        |      0.9 |  0.5097 |  0.5503 | -7.4 %      |         9.31e-10 | 4.47e-08 |
| SAC-parts < AC-parts       | toy6        |      1.1 |  0.6114 |  0.673  | -9.2 %      |         9.31e-10 | 4.47e-08 |
| SAC-parts < AC-parts       | abilene10   |      0.7 |  0.4057 |  0.4185 | -3.1 %      |         9.31e-10 | 4.47e-08 |
| SAC-parts < AC-parts       | abilene10   |      0.9 |  0.5117 |  0.5371 | -4.7 %      |         9.31e-10 | 4.47e-08 |
| SAC-parts < AC-parts       | abilene10   |      1.1 |  0.6223 |  0.655  | -5.0 %      |         9.31e-10 | 4.47e-08 |
| TD3-parts < AC-parts       | toy6        |      0.7 |  0.4307 |  0.4209 | +2.3 %      |         1        | 1        |
| TD3-parts < AC-parts       | toy6        |      0.9 |  0.5548 |  0.5503 | +0.8 %      |         1        | 1        |
| TD3-parts < AC-parts       | toy6        |      1.1 |  0.6597 |  0.673  | -2.0 %      |         0.185    | 1        |
| TD3-parts < AC-parts       | abilene10   |      0.7 |  0.4407 |  0.4185 | +5.3 %      |         1        | 1        |
| TD3-parts < AC-parts       | abilene10   |      0.9 |  0.5564 |  0.5371 | +3.6 %      |         1        | 1        |
| TD3-parts < AC-parts       | abilene10   |      1.1 |  0.6738 |  0.655  | +2.9 %      |         1        | 1        |
| AC-parts < AC-poids        | toy6        |      0.7 |  0.4209 |  0.4131 | +1.9 %      |         1        | 1        |
| AC-parts < AC-poids        | toy6        |      0.9 |  0.5503 |  0.5444 | +1.1 %      |         0.933    | 1        |
| AC-parts < AC-poids        | toy6        |      1.1 |  0.673  |  0.6537 | +3.0 %      |         0.968    | 1        |
| AC-parts < AC-poids        | abilene10   |      0.7 |  0.4185 |  0.4482 | -6.6 %      |         9.31e-10 | 4.47e-08 |
| AC-parts < AC-poids        | abilene10   |      0.9 |  0.5371 |  0.5671 | -5.3 %      |         1.77e-08 | 7.08e-07 |
| AC-parts < AC-poids        | abilene10   |      1.1 |  0.655  |  0.6993 | -6.3 %      |         9.31e-10 | 4.47e-08 |
| SAC-parts < LP-static      | toy6        |      0.7 |  0.3929 |  0.3425 | +14.7 %     |         1        | 1        |
| SAC-parts < LP-static      | toy6        |      0.9 |  0.5097 |  0.4545 | +12.1 %     |         1        | 1        |
| SAC-parts < LP-static      | toy6        |      1.1 |  0.6114 |  0.5396 | +13.3 %     |         1        | 1        |
| SAC-parts < LP-static      | abilene10   |      0.7 |  0.4057 |  0.3816 | +6.3 %      |         1        | 1        |
| SAC-parts < LP-static      | abilene10   |      0.9 |  0.5117 |  0.4893 | +4.6 %      |         1        | 1        |
| SAC-parts < LP-static      | abilene10   |      1.1 |  0.6223 |  0.593  | +4.9 %      |         1        | 1        |

Wilcoxon apparié sur les jours ; Holm sur l'ensemble de la famille. Analyses non pré-enregistrées : à lire comme indicatives.
