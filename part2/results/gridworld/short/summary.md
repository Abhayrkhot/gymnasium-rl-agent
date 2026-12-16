Grid world 5 x 5, start (0, 0), goal (4, 4), obstacles [(1, 1), (2, 3), (3, 1)], episode cap 50 steps. Q-learning alpha 0.1, gamma 0.99, epsilon 1.0 to 0.01. Each cell: mean over 10 seeds (range in brackets).

Main runs (epsilon decays over the first half of each budget):

| | 10 episodes | 20 episodes | 30 episodes | 50 episodes |
|---|---|---|---|---|
| epsilon decays over | episodes 1-5 | episodes 1-10 | episodes 1-15 | episodes 1-25 |
| greedy path from (0, 0) after training | 50 steps, return -89 (-246 to -50), goal reached 0/10 | 50 steps, return -90 (-250 to -50), goal reached 0/10 | 37 (8 to 50) steps, return -54 (-250 to +3), goal reached 3/10 | 33 (8 to 50) steps, return -48 (-238 to +3), goal reached 4/10 |
| greedy path optimal from episode | never | never | 30 (29 to 30), never in 7 seeds | 50 (49 to 50), never in 6 seeds |
| 100-episode moving average first >= 2.5 | never | never | never | never |
| mean training return, last 100 episodes | -51.54 (-59.20 to -36.30) | -38.52 (-42.95 to -32.90) | -33.14 (-36.90 to -28.60) | -25.97 (-29.40 to -22.92) |
| mean training return, all episodes | -51.5 (-59.2 to -36.3) | -38.5 (-43.0 to -32.9) | -33.1 (-36.9 to -28.6) | -26.0 (-29.4 to -22.9) |
| cells where the greedy action is a shortest-path move | 12.5 (9.0 to 14.0) of 21 | 15.4 (14.0 to 17.0) of 21 | 17.0 (15.0 to 19.0) of 21 | 19.6 (18.0 to 21.0) of 21 |
| seeds with an optimal policy in every cell | 0/10 | 0/10 | 0/10 | 2/10 |
| mean abs error of max Q vs V* (21 cells) | 6.7 (6.6 to 6.8) | 6.7 (6.6 to 6.8) | 6.5 (6.4 to 6.6) | 5.9 (5.8 to 6.1) |
| training time per run | 2 ms | 4 ms | 4 ms | 6 ms |

Ablation (epsilon decays over the first 250 episodes for every budget):

| | 10 episodes | 20 episodes | 30 episodes | 50 episodes |
|---|---|---|---|---|
| epsilon decays over | episodes 1-250 | episodes 1-250 | episodes 1-250 | episodes 1-250 |
| greedy path from (0, 0) after training | 50 steps, return -107 (-242 to -50), goal reached 0/10 | 46 (8 to 50) steps, return -45 (-50 to +3), goal reached 1/10 | 25 (8 to 50) steps, return -18 (-50 to +3), goal reached 6/10 | 8 steps, return +3, goal reached 10/10 |
| greedy path optimal from episode | never | 20, never in 9 seeds | 26 (24 to 30), never in 4 seeds | 38 (25 to 48) |
| 100-episode moving average first >= 2.5 | never | never | never | never |
| mean training return, last 100 episodes | -104.89 (-120.60 to -88.90) | -100.22 (-111.40 to -90.00) | -96.48 (-103.43 to -90.47) | -87.87 (-96.90 to -80.24) |
| mean training return, all episodes | -104.9 (-120.6 to -88.9) | -100.2 (-111.4 to -90.0) | -96.5 (-103.4 to -90.5) | -87.9 (-96.9 to -80.2) |
| cells where the greedy action is a shortest-path move | 12.0 (11.0 to 15.0) of 21 | 16.3 (14.0 to 18.0) of 21 | 19.0 (17.0 to 20.0) of 21 | 21.0 of 21 |
| seeds with an optimal policy in every cell | 0/10 | 0/10 | 0/10 | 10/10 |
| mean abs error of max Q vs V* (21 cells) | 6.7 (6.6 to 6.8) | 6.8 (6.6 to 7) | 6.8 (6.6 to 7) | 6.3 (6.1 to 6.6) |
| training time per run | 2 ms | 3 ms | 5 ms | 8 ms |
