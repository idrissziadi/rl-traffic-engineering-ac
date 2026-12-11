### Tests des hypothèses pré-enregistrées (test, avec pics)

| Hypothèse   | Topologie   |   Charge | Référence   |   MLU AC-parts |   MLU réf. | Réduction vs réf.   | Seeds < réf.   |   p brute |   p Holm | Verdict      |
|:------------|:------------|---------:|:------------|---------------:|-----------:|:--------------------|:---------------|----------:|---------:|:-------------|
| H1          | toy6        |      0.7 | ECMP-K      |         0.4209 |     0.7301 | +42.4 %             | 5/5            |  9.31e-10 | 5.59e-09 | H1 soutenue  |
| H1          | toy6        |      0.9 | ECMP-K      |         0.5503 |     0.9567 | +42.5 %             | 5/5            |  9.31e-10 | 5.59e-09 | H1 soutenue  |
| H1          | toy6        |      1.1 | ECMP-K      |         0.673  |     1.1508 | +41.5 %             | 5/5            |  9.31e-10 | 5.59e-09 | H1 soutenue  |
| H1          | abilene10   |      0.7 | ECMP-K      |         0.4185 |     0.7332 | +42.9 %             | 5/5            |  9.31e-10 | 5.59e-09 | H1 soutenue  |
| H1          | abilene10   |      0.9 | ECMP-K      |         0.5371 |     0.9387 | +42.8 %             | 5/5            |  9.31e-10 | 5.59e-09 | H1 soutenue  |
| H1          | abilene10   |      1.1 | ECMP-K      |         0.655  |     1.1446 | +42.8 %             | 5/5            |  9.31e-10 | 5.59e-09 | H1 soutenue  |
| H2          | toy6        |      0.7 | LP-static   |         0.4209 |     0.3425 | -22.9 %             | 0/5            |  1        | 1        | non soutenue |
| H2          | toy6        |      0.9 | LP-static   |         0.5503 |     0.4545 | -21.1 %             | 0/5            |  1        | 1        | non soutenue |
| H2          | toy6        |      1.1 | LP-static   |         0.673  |     0.5396 | -24.7 %             | 0/5            |  1        | 1        | non soutenue |
| H2          | abilene10   |      0.7 | LP-static   |         0.4185 |     0.3816 | -9.7 %              | 0/5            |  1        | 1        | non soutenue |
| H2          | abilene10   |      0.9 | LP-static   |         0.5371 |     0.4893 | -9.8 %              | 0/5            |  1        | 1        | non soutenue |
| H2          | abilene10   |      1.1 | LP-static   |         0.655  |     0.593  | -10.4 %             | 0/5            |  1        | 1        | non soutenue |

Wilcoxon signé apparié unilatéral sur les 30 jours (AC moyenné sur 5 seeds) ; H1 : MLU_AC < 0,9 × MLU_ECMP-K ; H2 : MLU_AC < MLU_LP-static ; Holm sur 6 tests par hypothèse ; robustesse : chaque seed sous la référence.
