Grid world 5 x 5, start (0, 0), goal (4, 4), obstacles [(1, 1), (2, 3), (3, 1)], episode cap 50 steps. Q-learning alpha 0.1, gamma 0.99, epsilon 1.0 to 0.01. Each cell: mean over 10 seeds (range in brackets).

Main runs (epsilon decays over the first half of each budget):

| | 500 episodes | 1,000 episodes | 2,000 episodes |
|---|---|---|---|
| epsilon decays over | episodes 1-250 | episodes 1-500 | episodes 1-1,000 |
| greedy path from (0, 0) after training | 8 steps, return +3, goal reached 10/10 | 8 steps, return +3, goal reached 10/10 | 8 steps, return +3, goal reached 10/10 |
| greedy path optimal from episode | 40 (25 to 58) | 34 (26 to 40) | 39 (30 to 51) |
| 100-episode moving average first >= 2.5 | 319 (314 to 324) | 559 (544 to 568) | 1041 (1014 to 1064) |
| mean training return, last 100 episodes | +2.81 (+2.72 to +2.98) | +2.77 (+2.61 to +2.86) | +2.82 (+2.70 to +2.94) |
| mean training return, all episodes | -13.4 (-15.0 to -12.2) | -13.1 (-14.1 to -12.3) | -13.1 (-14.0 to -12.6) |
| cells where the greedy action is a shortest-path move | 20.9 (20.0 to 21.0) of 21 | 20.9 (20.0 to 21.0) of 21 | 21.0 of 21 |
| seeds with an optimal policy in every cell | 9/10 | 9/10 | 10/10 |
| mean abs error of max Q vs V* (21 cells) | 1.654 (0.990 to 2.190) | 0.383 (0.169 to 0.928) | 0.014 (0.001 to 0.066) |
| training time per run | 44 ms | 82 ms | 167 ms |

Ablation (epsilon decays over the first 250 episodes for every budget):

| | 500 episodes | 1,000 episodes | 2,000 episodes |
|---|---|---|---|
| epsilon decays over | episodes 1-250 | episodes 1-250 | episodes 1-250 |
| greedy path from (0, 0) after training | 8 steps, return +3, goal reached 10/10 | 8 steps, return +3, goal reached 10/10 | 8 steps, return +3, goal reached 10/10 |
| greedy path optimal from episode | 40 (25 to 58) | 40 (25 to 58) | 40 (25 to 58) |
| 100-episode moving average first >= 2.5 | 319 (314 to 324) | 319 (314 to 324) | 319 (314 to 324) |
| mean training return, last 100 episodes | +2.81 (+2.72 to +2.98) | +2.77 (+2.70 to +2.86) | +2.85 (+2.66 to +2.98) |
| mean training return, all episodes | -13.4 (-15.0 to -12.2) | -5.3 (-6.1 to -4.7) | -1.2 (-1.6 to -0.9) |
| cells where the greedy action is a shortest-path move | 20.9 (20.0 to 21.0) of 21 | 20.9 (20.0 to 21.0) of 21 | 20.9 (20.0 to 21.0) of 21 |
| seeds with an optimal policy in every cell | 9/10 | 9/10 | 9/10 |
| mean abs error of max Q vs V* (21 cells) | 1.654 (0.990 to 2.190) | 1.623 (0.938 to 2.188) | 1.533 (0.825 to 2.093) |
| training time per run | 41 ms | 72 ms | 140 ms |
