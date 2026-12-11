### Hyperparamètres utilisés (grille principale)

| Méthode              | AC-parts[long]   | AC-parts   | AC-poids[long]   | AC-poids   | SAC-parts   | SAC-poids   | TD3-parts   | TD3-poids   |
|:---------------------|:-----------------|:-----------|:-----------------|:-----------|:------------|:------------|:------------|:------------|
| hidden               | [64, 64]         | [64, 64]   | [64, 64]         | [64, 64]   | nan         | nan         | nan         | nan         |
| activation           | tanh             | tanh       | tanh             | tanh       | nan         | nan         | nan         | nan         |
| n_envs               | 8                | 8          | 8                | 8          | 1           | 1           | 1           | 1           |
| n_steps              | 8                | 8          | 8                | 8          | nan         | nan         | nan         | nan         |
| gamma                | 0.9              | 0.9        | 0.9              | 0.9        | 0.9         | 0.9         | 0.9         | 0.9         |
| gae_lambda           | 0.95             | 0.95       | 0.95             | 0.95       | nan         | nan         | nan         | nan         |
| lr_actor             | 0.001            | 0.001      | 0.001            | 0.001      | nan         | nan         | nan         | nan         |
| lr_critic            | 0.001            | 0.001      | 0.001            | 0.001      | nan         | nan         | nan         | nan         |
| ent_coef             | 0.0              | 0.0        | 0.0              | 0.0        | auto        | auto        | nan         | nan         |
| max_grad_norm        | 0.5              | 0.5        | 0.5              | 0.5        | nan         | nan         | nan         | nan         |
| log_std_init         | -0.5             | -0.5       | -0.5             | -0.5       | nan         | nan         | nan         | nan         |
| log_std_min          | -5.0             | -5.0       | -5.0             | -5.0       | nan         | nan         | nan         | nan         |
| log_std_max          | 0.5              | 0.5        | 0.5              | 0.5        | nan         | nan         | nan         | nan         |
| normalize_advantages | True             | True       | True             | True       | nan         | nan         | nan         | nan         |
| normalize_obs        | True             | True       | True             | True       | nan         | nan         | nan         | nan         |
| total_steps          | 2000000          | 150000     | 2000000          | 150000     | 150000      | 150000      | 150000      | 150000      |
| eval_freq            | 50000            | 10000      | 50000            | 10000      | 10000       | 10000       | 10000       | 10000       |
| net_arch             | nan              | nan        | nan              | nan        | [64, 64]    | [64, 64]    | [64, 64]    | [64, 64]    |
| learning_rate        | nan              | nan        | nan              | nan        | 0.001       | 0.001       | 0.001       | 0.001       |
| buffer_size          | nan              | nan        | nan              | nan        | 300000      | 300000      | 300000      | 300000      |
| learning_starts      | nan              | nan        | nan              | nan        | 5000        | 5000        | 5000        | 5000        |
| batch_size           | nan              | nan        | nan              | nan        | 256         | 256         | 256         | 256         |
| tau                  | nan              | nan        | nan              | nan        | 0.005       | 0.005       | 0.005       | 0.005       |
| train_freq           | nan              | nan        | nan              | nan        | 1           | 1           | 1           | 1           |
| gradient_steps       | nan              | nan        | nan              | nan        | 1           | 1           | 1           | 1           |
| target_entropy       | nan              | nan        | nan              | nan        | auto        | auto        | nan         | nan         |
| action_noise_sigma   | nan              | nan        | nan              | nan        | nan         | nan         | 0.1         | 0.1         |
| policy_delay         | nan              | nan        | nan              | nan        | nan         | nan         | 2           | 2           |
