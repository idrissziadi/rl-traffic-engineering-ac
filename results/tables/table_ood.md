### Test hors distribution (autre matrice de gravité, pics ×5–6) : MLU moyenne

| Topologie   | Méthode        |   0.7 forts |   0.7 non |   0.9 forts |   0.9 non |
|:------------|:---------------|------------:|----------:|------------:|----------:|
| abilene10   | AC-parts       |       0.785 |     0.64  |       1.165 |     0.905 |
| abilene10   | AC-parts[long] |       0.87  |     0.731 |       1.169 |     1.014 |
| abilene10   | AC-poids       |       0.903 |     0.715 |       1.212 |     0.966 |
| abilene10   | AC-poids[long] |       0.732 |     0.598 |       0.932 |     0.774 |
| abilene10   | ECMP-K         |       1.215 |     1.065 |       1.549 |     1.368 |
| abilene10   | ECMP-min       |       1.699 |     1.473 |       2.13  |     1.904 |
| abilene10   | Greedy(t-1)    |       0.487 |     0.413 |       0.614 |     0.529 |
| abilene10   | LP(t-1)        |       0.5   |     0.424 |       0.629 |     0.544 |
| abilene10   | LP-oracle      |       0.465 |     0.404 |       0.586 |     0.518 |
| abilene10   | LP-static      |       0.68  |     0.558 |       0.861 |     0.712 |
| abilene10   | OSPF-InvCap    |       0.802 |     0.701 |       1.008 |     0.899 |
| abilene10   | SAC-parts      |       0.672 |     0.559 |       0.853 |     0.71  |
| abilene10   | SAC-poids      |       0.819 |     0.691 |       1.038 |     0.897 |
| abilene10   | SP             |       1.699 |     1.473 |       2.13  |     1.904 |
| abilene10   | TD3-parts      |       0.717 |     0.605 |       0.929 |     0.781 |
| abilene10   | TD3-poids      |       0.807 |     0.687 |       1.029 |     0.879 |
| toy6        | AC-parts       |       0.668 |     0.648 |       0.88  |     0.848 |
| toy6        | AC-parts[long] |       0.678 |     0.653 |       0.887 |     0.849 |
| toy6        | AC-poids       |       0.664 |     0.641 |       0.875 |     0.835 |
| toy6        | AC-poids[long] |       0.655 |     0.637 |       0.865 |     0.827 |
| toy6        | ECMP-K         |       0.674 |     0.668 |       0.872 |     0.869 |
| toy6        | ECMP-min       |       0.66  |     0.655 |       0.856 |     0.852 |
| toy6        | Greedy(t-1)    |       0.618 |     0.62  |       0.8   |     0.805 |
| toy6        | LP(t-1)        |       0.618 |     0.619 |       0.801 |     0.805 |
| toy6        | LP-oracle      |       0.617 |     0.619 |       0.799 |     0.805 |
| toy6        | LP-static      |       0.689 |     0.676 |       0.892 |     0.879 |
| toy6        | OSPF-InvCap    |       0.632 |     0.631 |       0.819 |     0.82  |
| toy6        | SAC-parts      |       0.658 |     0.647 |       0.855 |     0.837 |
| toy6        | SAC-poids      |       0.647 |     0.636 |       0.847 |     0.829 |
| toy6        | SP             |       0.631 |     0.619 |       0.834 |     0.805 |
| toy6        | TD3-parts      |       0.687 |     0.672 |       0.902 |     0.887 |
| toy6        | TD3-poids      |       0.643 |     0.627 |       0.844 |     0.812 |

Agents non réentraînés ; charge « nominale » = échelle calibrée sur la matrice nominale (la MLU réelle de l'ECMP est donc différente).
