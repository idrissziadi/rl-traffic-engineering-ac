### Ablations de l'AC maison (abilene10, forme A, 600 000 pas, test avec pics, charges 0,7 à 1,1)

| Variante                | MLU moy. [IC 95 %]   | Δ vs réf.   |   p (bilatéral) |   Réaction moy. (pas) |   Churn |   p Holm |
|:------------------------|:---------------------|:------------|----------------:|----------------------:|--------:|---------:|
| référence (γ=0,9)       | 0.489 [0.469, 0.509] | +0.0 %      |                 |                  3.55 |  0.0367 |          |
| γ = 0 (bandit)          | 0.479 [0.461, 0.497] | -2.0 %      |        3.48e-15 |                  3.49 |  0.0331 | 1.74e-14 |
| sans utilisation t−1    | 0.485 [0.466, 0.504] | -0.7 %      |        5.98e-05 |                  3.69 |  0.032  | 5.98e-05 |
| demande courante d(t)   | 0.484 [0.464, 0.503] | -1.1 %      |        1.2e-08  |                  3.63 |  0.0202 | 2.4e-08  |
| récompense lissée (LSE) | 0.494 [0.474, 0.515] | +1.1 %      |        2.08e-10 |                  3.55 |  0.0273 | 6.24e-10 |
| pénalité de churn       | 0.496 [0.476, 0.516] | +1.4 %      |        5.49e-13 |                  3.75 |  0.0255 | 2.2e-12  |

Wilcoxon bilatéral apparié (jours × charges, moyenne sur 5 seeds) contre la référence au même budget ; Holm sur les 5 variantes. Réaction moyenne sur les pics impactants (censurée à la durée du pic).
