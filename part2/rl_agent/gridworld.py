"""A 5 x 5 grid world as a custom Gymnasium environment.

The agent starts at (0, 0) and must reach the goal at (4, 4) without stepping
onto the three obstacles. Positions are (row, col) with row 0 at the top, so
"Up" decreases the row and "Right" increases the column.

Rewards (one per step):

* +10 for the move that reaches the goal (the episode then terminates)
* -1 for any other valid move
* -5 for bumping into an obstacle (the agent stays where it is)
* -5 for trying to leave the grid (the agent stays where it is)

``gym.make("GridWorld-v0")`` adds a ``TimeLimit`` of 50 steps, so an episode
that has not reached the goal by step 50 is truncated. The shortest route from
the start takes 8 moves, so the best possible return is 7 x (-1) + 10 = +3.

    >>> import gymnasium as gym
    >>> import rl_agent.gridworld  # registers GridWorld-v0
    >>> env = gym.make("GridWorld-v0", render_mode="ansi")
"""

from __future__ import annotations

from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

Position = tuple[int, int]

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTION_NAMES = ("Up", "Down", "Left", "Right")
ACTION_DELTAS: tuple[Position, ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))

SIZE = 5
START: Position = (0, 0)
GOAL: Position = (4, 4)
OBSTACLES: tuple[Position, ...] = ((1, 1), (2, 3), (3, 1))
MAX_EPISODE_STEPS = 50

REWARD_GOAL = 10.0
REWARD_MOVE = -1.0
REWARD_OBSTACLE = -5.0
REWARD_OFF_GRID = -5.0

ENV_ID = "GridWorld-v0"


class GridWorldEnv(gym.Env):
    """Deterministic grid world with a ``Discrete(size * size)`` state and 4 actions.

    The observation is the cell index ``row * size + col``. ``info`` carries the
    agent's ``position`` and, after a step, the ``event``: ``"move"``,
    ``"obstacle"``, ``"off_grid"`` or ``"goal"``.

    ``reset(options={"start": (row, col)})`` starts from another free cell. Training
    always starts from ``start``; the option is there to evaluate a learned policy
    from every cell.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(
        self,
        render_mode: str | None = None,
        size: int = SIZE,
        start: Position = START,
        goal: Position = GOAL,
        obstacles: tuple[Position, ...] = OBSTACLES,
    ):
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"render_mode must be one of {self.metadata['render_modes']}, got {render_mode!r}")
        self.render_mode = render_mode
        self.size = size
        self.start = tuple(start)
        self.goal = tuple(goal)
        self.obstacles = frozenset(tuple(o) for o in obstacles)
        for name, cell in (("start", self.start), ("goal", self.goal), *(("obstacle", o) for o in self.obstacles)):
            if not self.in_grid(cell):
                raise ValueError(f"{name} {cell} is outside the {size} x {size} grid")
        if self.start in self.obstacles or self.goal in self.obstacles or self.start == self.goal:
            raise ValueError("start, goal and obstacles must be distinct cells")

        self.observation_space = spaces.Discrete(size * size)
        self.action_space = spaces.Discrete(len(ACTION_DELTAS))
        self.position: Position = self.start

    # Pure helpers, shared by step() and by the planners used to check the learned policy.

    def in_grid(self, cell: Position) -> bool:
        return 0 <= cell[0] < self.size and 0 <= cell[1] < self.size

    def to_state(self, cell: Position) -> int:
        return cell[0] * self.size + cell[1]

    def to_cell(self, state: int) -> Position:
        return divmod(int(state), self.size)

    def free_cells(self) -> list[Position]:
        return [(r, c) for r in range(self.size) for c in range(self.size) if (r, c) not in self.obstacles]

    def transition(self, cell: Position, action: int) -> tuple[Position, float, bool, str]:
        """Where ``action`` from ``cell`` leads: (next cell, reward, terminated, event)."""
        dr, dc = ACTION_DELTAS[action]
        target = (cell[0] + dr, cell[1] + dc)
        if not self.in_grid(target):
            return cell, REWARD_OFF_GRID, False, "off_grid"
        if target in self.obstacles:
            return cell, REWARD_OBSTACLE, False, "obstacle"
        if target == self.goal:
            return target, REWARD_GOAL, True, "goal"
        return target, REWARD_MOVE, False, "move"

    def shortest_distances(self) -> dict[Position, int]:
        """Fewest moves from every free cell to the goal (breadth-first search back from the goal)."""
        dist = {self.goal: 0}
        queue = deque([self.goal])
        while queue:
            cell = queue.popleft()
            for dr, dc in ACTION_DELTAS:
                prev = (cell[0] + dr, cell[1] + dc)
                if self.in_grid(prev) and prev not in self.obstacles and prev not in dist:
                    dist[prev] = dist[cell] + 1
                    queue.append(prev)
        return dist

    # Gymnasium API

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        start = tuple(options["start"]) if options and "start" in options else self.start
        if not self.in_grid(start) or start in self.obstacles or start == self.goal:
            raise ValueError(f"cannot start at {start}: it must be a free, non-goal cell")
        self.position = start
        return self.to_state(self.position), {"position": self.position}

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action {action!r}")
        self.position, reward, terminated, event = self.transition(self.position, int(action))
        # Truncation at 50 steps comes from the TimeLimit wrapper that gym.make adds.
        return self.to_state(self.position), reward, terminated, False, {"position": self.position, "event": event}

    def render(self):
        if self.render_mode == "ansi":
            return self.grid_text()
        return None

    def grid_text(self, position: Position | None = None) -> str:
        """The grid as text: A agent, S start, G goal, # obstacle, . free."""
        position = self.position if position is None else position
        rows = []
        for r in range(self.size):
            cells = []
            for c in range(self.size):
                cell = (r, c)
                if cell == position:
                    cells.append("A")
                elif cell in self.obstacles:
                    cells.append("#")
                elif cell == self.goal:
                    cells.append("G")
                elif cell == self.start:
                    cells.append("S")
                else:
                    cells.append(".")
            rows.append(" ".join(cells))
        return "\n".join(rows) + "\n"


def optimal_q_values(env: GridWorldEnv, gamma: float, tol: float = 1e-10) -> np.ndarray:
    """Q* by value iteration on the known, deterministic model (used only to check learning)."""
    q = np.zeros((env.observation_space.n, env.action_space.n))
    cells = [c for c in env.free_cells() if c != env.goal]
    while True:
        v = q.max(axis=1)
        v[env.to_state(env.goal)] = 0.0
        new_q = q.copy()
        for cell in cells:
            s = env.to_state(cell)
            for a in range(env.action_space.n):
                nxt, reward, terminated, _ = env.transition(cell, a)
                new_q[s, a] = reward + (0.0 if terminated else gamma * v[env.to_state(nxt)])
        if np.abs(new_q - q).max() < tol:
            return new_q
        q = new_q


if ENV_ID not in gym.registry:
    gym.register(id=ENV_ID, entry_point=GridWorldEnv, max_episode_steps=MAX_EPISODE_STEPS)
