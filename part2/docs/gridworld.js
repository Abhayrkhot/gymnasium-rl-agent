// The grid world and the tabular Q-learning agent, ported line for line from
// rl_agent/gridworld.py and rl_agent/q_learning.py so they can run in a browser.
// tests/test_web_demo.py runs this file under Node and checks it against the Python code.
//
// States are cell indices row * 5 + col, row 0 at the top. Actions: 0 Up, 1 Down, 2 Left, 3 Right.

export const SIZE = 5;
export const START = [0, 0];
export const GOAL = [4, 4];
export const OBSTACLES = [[1, 1], [2, 3], [3, 1]];
export const MAX_EPISODE_STEPS = 50;

export const REWARD_GOAL = 10;
export const REWARD_MOVE = -1;
export const REWARD_OBSTACLE = -5;
export const REWARD_OFF_GRID = -5;

export const ACTION_NAMES = ["Up", "Down", "Left", "Right"];
export const ACTION_DELTAS = [[-1, 0], [1, 0], [0, -1], [0, 1]];
export const N_STATES = SIZE * SIZE;
export const N_ACTIONS = ACTION_DELTAS.length;

export const toState = (row, col) => row * SIZE + col;
export const toCell = (state) => [Math.floor(state / SIZE), state % SIZE];
export const inGrid = (row, col) => row >= 0 && row < SIZE && col >= 0 && col < SIZE;

export const START_STATE = toState(...START);
export const GOAL_STATE = toState(...GOAL);
const OBSTACLE_STATES = new Set(OBSTACLES.map(([r, c]) => toState(r, c)));
export const isObstacle = (state) => OBSTACLE_STATES.has(state);

/** Free cells (not obstacles), the goal included. */
export function freeStates() {
  const out = [];
  for (let s = 0; s < N_STATES; s++) if (!isObstacle(s)) out.push(s);
  return out;
}

/** The 21 cells a policy is judged on: free and not the goal. */
export const POLICY_STATES = freeStates().filter((s) => s !== GOAL_STATE);

/** Where `action` from `state` leads: {next, reward, terminated, event}. */
export function transition(state, action) {
  const [row, col] = toCell(state);
  const [dr, dc] = ACTION_DELTAS[action];
  const r = row + dr;
  const c = col + dc;
  if (!inGrid(r, c)) return { next: state, reward: REWARD_OFF_GRID, terminated: false, event: "off_grid" };
  const target = toState(r, c);
  if (isObstacle(target)) return { next: state, reward: REWARD_OBSTACLE, terminated: false, event: "obstacle" };
  if (target === GOAL_STATE) return { next: target, reward: REWARD_GOAL, terminated: true, event: "goal" };
  return { next: target, reward: REWARD_MOVE, terminated: false, event: "move" };
}

/** Fewest moves from every free cell to the goal (breadth-first search back from the goal); -1 elsewhere. */
export function shortestDistances() {
  const dist = new Array(N_STATES).fill(-1);
  dist[GOAL_STATE] = 0;
  const queue = [GOAL_STATE];
  while (queue.length) {
    const s = queue.shift();
    const [row, col] = toCell(s);
    for (const [dr, dc] of ACTION_DELTAS) {
      const r = row + dr;
      const c = col + dc;
      if (!inGrid(r, c)) continue;
      const prev = toState(r, c);
      if (!isObstacle(prev) && dist[prev] < 0) {
        dist[prev] = dist[s] + 1;
        queue.push(prev);
      }
    }
  }
  return dist;
}

/** Q* by value iteration on the known model; used only to score the learned table. */
export function optimalQValues(gamma, tol = 1e-10) {
  let q = new Float64Array(N_STATES * N_ACTIONS);
  for (;;) {
    const v = new Float64Array(N_STATES);
    for (let s = 0; s < N_STATES; s++) v[s] = rowMax(q, s);
    v[GOAL_STATE] = 0;
    const next = Float64Array.from(q);
    for (const s of POLICY_STATES) {
      for (let a = 0; a < N_ACTIONS; a++) {
        const t = transition(s, a);
        next[s * N_ACTIONS + a] = t.reward + (t.terminated ? 0 : gamma * v[t.next]);
      }
    }
    let diff = 0;
    for (let i = 0; i < q.length; i++) diff = Math.max(diff, Math.abs(next[i] - q[i]));
    q = next;
    if (diff < tol) return q;
  }
}

export function rowMax(q, s) {
  let m = -Infinity;
  for (let a = 0; a < N_ACTIONS; a++) m = Math.max(m, q[s * N_ACTIONS + a]);
  return m;
}

/** Actions that are optimal under Q* in each state (ties within 1e-9). */
export function optimalActionSets(qStar) {
  const sets = [];
  for (let s = 0; s < N_STATES; s++) {
    const m = rowMax(qStar, s);
    const best = new Set();
    for (let a = 0; a < N_ACTIONS; a++) if (Math.abs(qStar[s * N_ACTIONS + a] - m) <= 1e-9) best.add(a);
    sets.push(best);
  }
  return sets;
}

/** Small seeded generator (mulberry32). Not numpy's, so a given seed learns differently here than in Python. */
export function makeRng(seed) {
  let t = seed >>> 0;
  return () => {
    t = (t + 0x6d2b79f5) >>> 0;
    let x = t;
    x = Math.imul(x ^ (x >>> 15), x | 1);
    x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}

export const DEFAULT_CONFIG = Object.freeze({
  alpha: 0.1,
  gamma: 0.99,
  epsStart: 1.0,
  epsEnd: 0.01,
  epsDecayFraction: 0.5,
  epsDecayEpisodes: 0,
});

export class QLearningAgent {
  constructor(config = {}, seed = 0) {
    this.config = { ...DEFAULT_CONFIG, ...config };
    this.q = new Float64Array(N_STATES * N_ACTIONS);
    this.rng = makeRng(seed);
  }

  /** Linear decay from epsStart to epsEnd over the first half of the budget (or epsDecayEpisodes). */
  epsilon(episode, totalEpisodes) {
    const c = this.config;
    const decay = c.epsDecayEpisodes || Math.max(1, Math.round(c.epsDecayFraction * totalEpisodes));
    const frac = Math.min(1, episode / decay);
    return c.epsStart + frac * (c.epsEnd - c.epsStart);
  }

  /** Epsilon-greedy; ties between equal Q-values break at random, so an all-zero row explores. */
  act(state, epsilon) {
    if (this.rng() < epsilon) return Math.floor(this.rng() * N_ACTIONS);
    const m = rowMax(this.q, state);
    const ties = [];
    for (let a = 0; a < N_ACTIONS; a++) if (this.q[state * N_ACTIONS + a] === m) ties.push(a);
    return ties[Math.floor(this.rng() * ties.length)];
  }

  /** Deterministic greedy action (lowest index on ties), used for evaluation. */
  greedy(state) {
    let best = 0;
    for (let a = 1; a < N_ACTIONS; a++) if (this.q[state * N_ACTIONS + a] > this.q[state * N_ACTIONS + best]) best = a;
    return best;
  }

  /** One Q-learning step; returns the TD error. No bootstrap after reaching the goal. */
  update(state, action, reward, nextState, terminated) {
    const c = this.config;
    const target = terminated ? reward : reward + c.gamma * rowMax(this.q, nextState);
    const i = state * N_ACTIONS + action;
    const tdError = target - this.q[i];
    this.q[i] += c.alpha * tdError;
    return tdError;
  }

  value(state) {
    return rowMax(this.q, state);
  }
}

/** One greedy rollout (epsilon 0), cut off at the 50-step time limit. */
export function greedyEpisode(agent, start = START_STATE) {
  let state = start;
  const path = [state];
  let total = 0;
  let steps = 0;
  let terminated = false;
  while (!terminated && steps < MAX_EPISODE_STEPS) {
    const t = transition(state, agent.greedy(state));
    state = t.next;
    total += t.reward;
    steps += 1;
    terminated = t.terminated;
    path.push(state);
  }
  return { steps, return: total, reachedGoal: terminated, path };
}

/** Score the greedy policy from every one of the 21 cells, as policy_report does in Python. */
export function policyReport(agent, qStar, optimalSets, dist) {
  let optimalActions = 0;
  let optimalPaths = 0;
  let reaches = 0;
  let errSum = 0;
  const cells = {};
  for (const s of POLICY_STATES) {
    const a = agent.greedy(s);
    const actionOk = optimalSets[s].has(a);
    const ep = greedyEpisode(agent, s);
    const pathOk = ep.reachedGoal && ep.steps === dist[s];
    const err = Math.abs(agent.value(s) - rowMax(qStar, s));
    optimalActions += actionOk;
    optimalPaths += pathOk;
    reaches += ep.reachedGoal;
    errSum += err;
    cells[s] = { action: a, actionOk, pathOk, valueError: err };
  }
  return {
    cells: POLICY_STATES.length,
    optimalActions,
    optimalPaths,
    reachesGoal: reaches,
    valueErrorMean: errSum / POLICY_STATES.length,
    valueErrorStart: cells[START_STATE].valueError,
    perCell: cells,
  };
}

/**
 * The training loop of rl_agent.q_learning.train, cut into single environment steps so a page
 * can animate it. Each finished episode is followed by one greedy rollout from the start.
 */
export class Trainer {
  constructor(episodes, seed = 0, config = {}) {
    this.episodes = episodes;
    this.seed = seed;
    this.agent = new QLearningAgent(config, seed);
    this.history = { return: [], steps: [], reachedGoal: [], epsilon: [], obstacleHits: [], offGridHits: [] };
    this.evals = { steps: [], return: [], reachedGoal: [] };
    this.episode = 0; // finished episodes
    this.current = null; // the episode in progress
  }

  get done() {
    return this.episode >= this.episodes;
  }

  /** Advance one environment step. Returns the step taken, or null once the budget is used up. */
  step() {
    if (this.done) return null;
    if (!this.current) {
      this.current = {
        epsilon: this.agent.epsilon(this.episode, this.episodes),
        state: START_STATE,
        steps: 0,
        total: 0,
        obstacleHits: 0,
        offGridHits: 0,
        path: [START_STATE],
      };
    }
    const ep = this.current;
    const from = ep.state;
    const action = this.agent.act(from, ep.epsilon);
    const t = transition(from, action);
    ep.steps += 1;
    const truncated = ep.steps >= MAX_EPISODE_STEPS; // the TimeLimit wrapper
    this.agent.update(from, action, t.reward, t.next, t.terminated);
    ep.state = t.next;
    ep.total += t.reward;
    ep.path.push(t.next);
    if (t.event === "obstacle") ep.obstacleHits += 1;
    if (t.event === "off_grid") ep.offGridHits += 1;
    const finished = t.terminated || truncated;
    const info = { from, action, ...t, truncated, finished, episode: this.episode, stepInEpisode: ep.steps, total: ep.total };
    if (finished) this.finishEpisode(t.terminated);
    return info;
  }

  finishEpisode(terminated) {
    const ep = this.current;
    const h = this.history;
    h.return.push(ep.total);
    h.steps.push(ep.steps);
    h.reachedGoal.push(terminated);
    h.epsilon.push(ep.epsilon);
    h.obstacleHits.push(ep.obstacleHits);
    h.offGridHits.push(ep.offGridHits);
    const g = greedyEpisode(this.agent);
    this.evals.steps.push(g.steps);
    this.evals.return.push(g.return);
    this.evals.reachedGoal.push(g.reachedGoal);
    this.lastEpisode = ep;
    this.current = null;
    this.episode += 1;
  }

  /** Finish the episode in progress (or run a whole new one). */
  runEpisode() {
    const start = this.episode;
    while (!this.done && this.episode === start) this.step();
  }
}

/** Trailing mean over the last `window` values (fewer at the start), as _rolling does in Python. */
export function rolling(values, window) {
  const out = new Array(values.length);
  let sum = 0;
  for (let i = 0; i < values.length; i++) {
    sum += values[i];
    if (i >= window) sum -= values[i - window];
    out[i] = sum / Math.min(i + 1, window);
  }
  return out;
}
