| policy | seed | held-out return (100 episodes) | min | max | first eval >= 200 | env steps | wall time |
|---|---|---|---|---|---|---|---|
| random | n/a | -180.5 +/- 105.5 | -482 | -9 | n/a | n/a | n/a |
| Double DQN | 0 | 269.4 +/- 61.5 | -5 | 317 | 150,000 | 500,000 | 612 s |
| Double DQN | 1 | 259.7 +/- 73.1 | 35 | 319 | 250,000 | 500,000 | 610 s |
| Double DQN | 2 | 278.0 +/- 26.9 | 158 | 324 | 150,000 | 500,000 | 616 s |
| Dueling Double DQN, 3-step returns | 0 | 260.1 +/- 65.8 | 5 | 318 | 200,000 | 500,000 | 679 s |
| Dueling Double DQN, 3-step returns | 1 | 271.4 +/- 96.6 | -575 | 323 | 50,000 | 500,000 | 676 s |
| Dueling Double DQN, 3-step returns | 2 | 279.7 +/- 44.9 | 40 | 320 | 100,000 | 500,000 | 677 s |
| PPO, 16 vector envs | 0 | 235.2 +/- 39.5 | 12 | 279 | 737,280 | 999,424 | 167 s |
| PPO, 16 vector envs | 1 | 267.1 +/- 21.4 | 224 | 310 | 409,600 | 999,424 | 155 s |
| PPO, 16 vector envs | 2 | 257.9 +/- 20.6 | 218 | 295 | 589,824 | 999,424 | 165 s |
