Grid world 5 x 5, start (0, 0), goal (4, 4), obstacles [(1, 1), (2, 3), (3, 1)], episode cap 50 steps. Q-learning alpha 0.1, gamma 0.99, epsilon 1.0 to 0.01. Each cell: mean over 10 seeds (range in brackets).

Main runs (epsilon decays over the first half of each budget):

| | 500 episodes | 1,000 episodes | 2,000 episodes | 3,000 episodes | 4,000 episodes | 5,000 episodes |
|---|---|---|---|---|---|---|
| epsilon decays over | episodes 1-250 | episodes 1-500 | episodes 1-1,000 | episodes 1-1,500 | episodes 1-2,000 | episodes 1-2,500 |
| greedy path from (0, 0) after training | 8 steps, return +3, goal reached 10/10 | 8 steps, return +3, goal reached 10/10 | 8 steps, return +3, goal reached 10/10 | 8 steps, return +3, goal reached 10/10 | 8 steps, return +3, goal reached 10/10 | 8 steps, return +3, goal reached 10/10 |
| greedy path optimal from episode | 40 (25 to 58) | 34 (26 to 40) | 39 (30 to 51) | 38 (28 to 61) | 38 (27 to 61) | 42 (25 to 61) |
| 100-episode moving average first >= 2.5 | 319 (314 to 324) | 559 (544 to 568) | 1041 (1014 to 1064) | 1524 (1489 to 1560) | 2006 (1975 to 2029) | 2506 (2468 to 2534) |
| mean training return, last 100 episodes | +2.81 (+2.72 to +2.98) | +2.77 (+2.61 to +2.86) | +2.82 (+2.70 to +2.94) | +2.81 (+2.64 to +2.95) | +2.84 (+2.74 to +2.94) | +2.85 (+2.79 to +2.90) |
| mean training return, all episodes | -13.4 (-15.0 to -12.2) | -13.1 (-14.1 to -12.3) | -13.1 (-14.0 to -12.6) | -13.1 (-13.4 to -12.4) | -13.2 (-13.8 to -12.6) | -13.2 (-13.6 to -12.8) |
| cells where the greedy action is a shortest-path move | 20.9 (20.0 to 21.0) of 21 | 20.9 (20.0 to 21.0) of 21 | 21.0 of 21 | 21.0 of 21 | 21.0 of 21 | 21.0 of 21 |
| seeds with an optimal policy in every cell | 9/10 | 9/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| mean abs error of max Q vs V* (21 cells) | 1.7 (0.99 to 2.2) | 0.38 (0.17 to 0.93) | 0.014 (0.00059 to 0.066) | 0.0056 (2.3e-05 to 0.046) | 4.8e-05 (4.2e-08 to 0.00027) | 1.6e-06 (2.3e-14 to 1.2e-05) |
| training time per run | 39 ms | 79 ms | 159 ms | 241 ms | 322 ms | 404 ms |

Ablation (epsilon decays over the first 250 episodes for every budget):

| | 500 episodes | 1,000 episodes | 2,000 episodes | 3,000 episodes | 4,000 episodes | 5,000 episodes |
|---|---|---|---|---|---|---|
| epsilon decays over | episodes 1-250 | episodes 1-250 | episodes 1-250 | episodes 1-250 | episodes 1-250 | episodes 1-250 |
| greedy path from (0, 0) after training | 8 steps, return +3, goal reached 10/10 | 8 steps, return +3, goal reached 10/10 | 8 steps, return +3, goal reached 10/10 | 8 steps, return +3, goal reached 10/10 | 8 steps, return +3, goal reached 10/10 | 8 steps, return +3, goal reached 10/10 |
| greedy path optimal from episode | 40 (25 to 58) | 40 (25 to 58) | 40 (25 to 58) | 40 (25 to 58) | 40 (25 to 58) | 40 (25 to 58) |
| 100-episode moving average first >= 2.5 | 319 (314 to 324) | 319 (314 to 324) | 319 (314 to 324) | 319 (314 to 324) | 319 (314 to 324) | 319 (314 to 324) |
| mean training return, last 100 episodes | +2.81 (+2.72 to +2.98) | +2.77 (+2.70 to +2.86) | +2.85 (+2.66 to +2.98) | +2.82 (+2.74 to +2.95) | +2.79 (+2.46 to +3.00) | +2.76 (+2.57 to +2.96) |
| mean training return, all episodes | -13.4 (-15.0 to -12.2) | -5.3 (-6.1 to -4.7) | -1.2 (-1.6 to -0.9) | +0.1 (-0.2 to +0.3) | +0.8 (+0.6 to +0.9) | +1.2 (+1.0 to +1.3) |
| cells where the greedy action is a shortest-path move | 20.9 (20.0 to 21.0) of 21 | 20.9 (20.0 to 21.0) of 21 | 20.9 (20.0 to 21.0) of 21 | 20.9 (20.0 to 21.0) of 21 | 20.9 (20.0 to 21.0) of 21 | 20.9 (20.0 to 21.0) of 21 |
| seeds with an optimal policy in every cell | 9/10 | 9/10 | 9/10 | 9/10 | 9/10 | 9/10 |
| mean abs error of max Q vs V* (21 cells) | 1.7 (0.99 to 2.2) | 1.6 (0.94 to 2.2) | 1.5 (0.82 to 2.1) | 1.5 (0.68 to 2) | 1.4 (0.62 to 2) | 1.3 (0.58 to 2) |
| training time per run | 39 ms | 69 ms | 130 ms | 191 ms | 253 ms | 314 ms |
