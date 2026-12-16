// The page around gridworld.js: training loop, grid view, charts, tiles and tooltips.
import * as G from "./gridworld.js";

const $ = (id) => document.getElementById(id);
const SVG_NS = "http://www.w3.org/2000/svg";
const MA_WINDOW = 100;
const Q_SCALE = 10; // Q-values at or beyond +/-10 get the full pole color
const WATCH_STEP_MS = 125;
const GREEDY_STEP_MS = 260;
const fmtInt = new Intl.NumberFormat("en-US");

// Python results for the same budgets (10 seeds each): 10 to 50 episodes from
// results/gridworld/short/summary.json, 500 to 5,000 from results/gridworld/summary.json.
// reached: seeds whose greedy agent gets from S to G after training. optFrom and ma are null when
// that never happens in a run that short.
const PYTHON_RESULTS = {
  10: { reached: 0, optFrom: null, ma: null, allOpt: 0, valueError: "6.7" },
  20: { reached: 0, optFrom: null, ma: null, allOpt: 0, valueError: "6.7" },
  30: { reached: 3, optFrom: "29 to 30 in those 3", ma: null, allOpt: 0, valueError: "6.5" },
  50: { reached: 4, optFrom: "49 to 50 in those 4", ma: null, allOpt: 2, valueError: "5.9" },
  500: { reached: 10, optFrom: "25 to 58", ma: 319, allOpt: 9, valueError: "1.7" },
  1000: { reached: 10, optFrom: "26 to 40", ma: 559, allOpt: 9, valueError: "0.38" },
  2000: { reached: 10, optFrom: "30 to 51", ma: 1041, allOpt: 10, valueError: "0.014" },
  3000: { reached: 10, optFrom: "28 to 61", ma: 1524, allOpt: 10, valueError: "0.0056" },
  4000: { reached: 10, optFrom: "27 to 61", ma: 2006, allOpt: 10, valueError: "0.000048" },
  5000: { reached: 10, optFrom: "25 to 61", ma: 2506, allOpt: 10, valueError: "0.0000016" },
};

const qStar = G.optimalQValues(G.DEFAULT_CONFIG.gamma);
const optimalSets = G.optimalActionSets(qStar);
const dist = G.shortestDistances();

const ui = {
  trainer: null,
  running: false,
  runUntil: 0, // train until this many episodes are finished
  greedyRun: null, // {path, rewards, index, acc} while the greedy agent is being animated
  selected: G.START_STATE, // where "Run greedy agent" starts
  lastStep: null,
  acc: 0,
  lastTs: 0,
  raf: 0,
  report: null,
  dirtyCharts: true,
  hoverEpisode: null,
  logCount: 0, // finished episodes already in the episode log
  logReached: 0, // of those, episodes that reached G
};

// ---------- colors ----------

const css = {};
function readColors() {
  const s = getComputedStyle(document.documentElement);
  for (const k of ["surface", "ink", "ink-2", "gridline", "axis", "series", "context", "obstacle", "div-neg", "div-mid", "div-pos"]) {
    css[k] = s.getPropertyValue(`--${k}`).trim();
  }
  css.lab = { neg: hexToOklab(css["div-neg"]), mid: hexToOklab(css["div-mid"]), pos: hexToOklab(css["div-pos"]) };
}

const toLin = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const fromLin = (c) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);
function hexToOklab(hex) {
  const [r, g, b] = [1, 3, 5].map((i) => toLin(parseInt(hex.slice(i, i + 2), 16) / 255));
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}
function oklabToHex([L, A, B]) {
  const l = (L + 0.3963377774 * A + 0.2158037573 * B) ** 3;
  const m = (L - 0.1055613458 * A - 0.0638541728 * B) ** 3;
  const s = (L - 0.0894841775 * A - 1.291485548 * B) ** 3;
  const rgb = [
    4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s,
  ];
  return "#" + rgb.map((c) => Math.round(Math.min(1, Math.max(0, fromLin(c))) * 255).toString(16).padStart(2, "0")).join("");
}
/** Diverging scale: red for negative Q, gray at 0, blue for positive, mixed in OKLab. */
function qColor(q) {
  const t = Math.max(-1, Math.min(1, q / Q_SCALE));
  const pole = t < 0 ? css.lab.neg : css.lab.pos;
  const k = Math.abs(t);
  return oklabToHex(css.lab.mid.map((v, i) => v + (pole[i] - v) * k));
}

// ---------- grid ----------

const CELL = 80;
const PAD = 5;
const cellX = (s) => PAD + G.toCell(s)[1] * CELL;
const cellY = (s) => PAD + G.toCell(s)[0] * CELL;
const center = (s) => [cellX(s) + CELL / 2, cellY(s) + CELL / 2];
const ARROW = "M0,-10 L7,-2 L2.5,-2 L2.5,9 L-2.5,9 L-2.5,-2 L-7,-2 Z";
const ARROW_ROTATION = [0, 180, 270, 90]; // Up, Down, Left, Right

function el(tag, attrs = {}, parent = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}

const gridNodes = { tris: {}, arrows: {}, badges: {}, circles: {} };
function buildGrid() {
  const svg = $("grid");
  svg.textContent = "";
  const defs = el("defs", {}, svg);
  const hatch = el("pattern", { id: "hatch", width: 8, height: 8, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" }, defs);
  el("line", { x1: 0, y1: 0, x2: 0, y2: 8, stroke: "var(--surface)", "stroke-width": 2, "stroke-opacity": 0.35 }, hatch);

  const cells = el("g", {}, svg);
  for (let s = 0; s < G.N_STATES; s++) {
    const x = cellX(s);
    const y = cellY(s);
    const g = el("g", { class: "cell", "data-s": s }, cells);
    if (G.isObstacle(s)) {
      g.classList.add("blocked");
      el("rect", { x, y, width: CELL, height: CELL, fill: "var(--obstacle)", stroke: "var(--surface)", "stroke-width": 2 }, g);
      el("rect", { x, y, width: CELL, height: CELL, fill: "url(#hatch)" }, g);
    } else if (s === G.GOAL_STATE) {
      g.classList.add("blocked");
      el("rect", { x, y, width: CELL, height: CELL, fill: "var(--div-mid)", stroke: "var(--surface)", "stroke-width": 2 }, g);
      const t = el("text", { x: x + CELL / 2, y: y + 38, "text-anchor": "middle", "font-size": 24, "font-weight": 700, fill: "var(--ink)" }, g);
      t.textContent = "G";
      const r = el("text", { x: x + CELL / 2, y: y + 58, "text-anchor": "middle", "font-size": 13, fill: "var(--ink-2)" }, g);
      r.textContent = "+10";
    } else {
      g.setAttribute("tabindex", "0");
      g.setAttribute("role", "button");
      const [r, c] = G.toCell(s);
      g.setAttribute("aria-label", `Run the greedy agent from row ${r}, column ${c}`);
      const cx = x + CELL / 2;
      const cy = y + CELL / 2;
      const corners = [[x, y], [x + CELL, y], [x + CELL, y + CELL], [x, y + CELL]];
      // Up: top edge, Down: bottom edge, Left: left edge, Right: right edge.
      const edges = [[0, 1], [3, 2], [0, 3], [1, 2]];
      gridNodes.tris[s] = edges.map(([i, j]) =>
        el("polygon", { points: `${corners[i]} ${corners[j]} ${cx},${cy}`, stroke: "var(--surface)", "stroke-width": 2, "stroke-linejoin": "round" }, g),
      );
    }
  }

  const pathLayer = el("g", { "pointer-events": "none" }, svg);
  gridNodes.pathHalo = el("polyline", { fill: "none", stroke: "var(--surface)", "stroke-width": 8, "stroke-linejoin": "round", "stroke-linecap": "round", "stroke-opacity": 0.9 }, pathLayer);
  gridNodes.path = el("polyline", { fill: "none", stroke: "var(--ink)", "stroke-width": 2.5, "stroke-linejoin": "round", "stroke-linecap": "round" }, pathLayer);

  const marks = el("g", { "pointer-events": "none" }, svg);
  for (const s of G.POLICY_STATES) {
    const [cx, cy] = center(s);
    gridNodes.circles[s] = el("circle", { cx, cy, r: 15, fill: "var(--surface)" }, marks);
    gridNodes.arrows[s] = el("path", { d: ARROW, fill: "var(--ink)" }, marks);
    const badge = el("g", { transform: `translate(${cellX(s) + CELL - 13},${cellY(s) + 13})` }, marks);
    el("circle", { r: 8, fill: "var(--ink)", stroke: "var(--surface)", "stroke-width": 2 }, badge);
    const bang = el("text", { y: 4, "text-anchor": "middle", "font-size": 12, "font-weight": 700, fill: "var(--surface)" }, badge);
    bang.textContent = "!";
    gridNodes.badges[s] = badge;
  }
  // Start label.
  const sx = cellX(G.START_STATE);
  const sy = cellY(G.START_STATE);
  el("rect", { x: sx + 4, y: sy + 4, width: 18, height: 18, rx: 4, fill: "var(--surface)" }, marks);
  const st = el("text", { x: sx + 13, y: sy + 18, "text-anchor": "middle", "font-size": 13, "font-weight": 700, fill: "var(--ink)" }, marks);
  st.textContent = "S";

  gridNodes.selected = el("rect", { width: CELL - 6, height: CELL - 6, rx: 6, fill: "none", stroke: "var(--ink)", "stroke-width": 2.5, "stroke-dasharray": "6 4" }, marks);
  gridNodes.agent = el("g", { class: "agent" }, marks);
  el("circle", { r: 13, fill: "var(--ink)", stroke: "var(--surface)", "stroke-width": 3 }, gridNodes.agent);
  el("circle", { r: 4, fill: "var(--surface)" }, gridNodes.agent);
}

function rowAllEqual(q, s) {
  const v = q[s * G.N_ACTIONS];
  for (let a = 1; a < G.N_ACTIONS; a++) if (q[s * G.N_ACTIONS + a] !== v) return false;
  return true;
}

function renderGrid() {
  const { agent } = ui.trainer;
  const q = agent.q;
  for (const s of G.POLICY_STATES) {
    gridNodes.tris[s].forEach((poly, a) => poly.setAttribute("fill", qColor(q[s * G.N_ACTIONS + a])));
    const a = agent.greedy(s);
    const [cx, cy] = center(s);
    const untrained = rowAllEqual(q, s);
    const arrow = gridNodes.arrows[s];
    arrow.setAttribute("transform", `translate(${cx},${cy}) rotate(${ARROW_ROTATION[a]})`);
    arrow.setAttribute("fill", untrained ? "var(--ink-2)" : "var(--ink)");
    arrow.setAttribute("opacity", untrained ? 0.45 : 1);
    gridNodes.badges[s].style.display = !untrained && !optimalSets[s].has(a) ? "" : "none";
  }

  // Greedy path from the selected cell, or the greedy run being animated.
  let path;
  if (ui.greedyRun) path = ui.greedyRun.path.slice(0, ui.greedyRun.index + 1);
  else path = G.greedyEpisode(agent, ui.selected).path;
  const pts = dedupeLoop(path).map((s) => center(s).join(",")).join(" ");
  gridNodes.path.setAttribute("points", pts);
  gridNodes.pathHalo.setAttribute("points", pts);

  const sel = gridNodes.selected;
  sel.setAttribute("x", cellX(ui.selected) + 3);
  sel.setAttribute("y", cellY(ui.selected) + 3);
  sel.style.display = ui.selected === G.START_STATE ? "none" : "";

  // Agent marker: shown while stepping through training or during a greedy run.
  let agentState = null;
  if (ui.greedyRun) agentState = ui.greedyRun.path[ui.greedyRun.index];
  else if (ui.lastStep) agentState = ui.lastStep.finished ? ui.lastStep.next : ui.trainer.current?.state ?? null;
  gridNodes.agent.style.display = agentState === null ? "none" : "";
  if (agentState !== null) {
    const [x, y] = center(agentState);
    gridNodes.agent.style.transform = `translate(${x}px, ${y}px)`;
  }
}

/** A greedy path that loops visits the same cells forever; draw each cell once. */
function dedupeLoop(path) {
  const seen = new Set();
  const out = [];
  for (const s of path) {
    out.push(s);
    if (seen.has(s)) break;
    seen.add(s);
  }
  return out;
}

// ---------- charts ----------

const M = { l: 42, r: 96, t: 14, b: 26 };

function niceStep(span, target = 5) {
  const raw = span / target;
  const p = 10 ** Math.floor(Math.log10(raw));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= raw) return m * p;
  return 10 * p;
}

function chartFrame(svg, height, budget, yLo, yHi, yTicks, tickLabel = String) {
  const W = Math.max(280, svg.clientWidth || 560);
  svg.setAttribute("viewBox", `0 0 ${W} ${height}`);
  svg.setAttribute("height", height);
  const pw = W - M.l - M.r;
  const ph = height - M.t - M.b;
  const x = (e) => M.l + (e / budget) * pw;
  const y = (v) => M.t + (1 - (v - yLo) / (yHi - yLo)) * ph;
  let out = "";
  for (const t of yTicks) {
    out += `<line x1="${M.l}" x2="${M.l + pw}" y1="${y(t)}" y2="${y(t)}" stroke="var(--gridline)" stroke-width="1"/>`;
    out += `<text x="${M.l - 6}" y="${y(t) + 4}" text-anchor="end">${tickLabel(t)}</text>`;
  }
  const xStep = niceStep(budget);
  for (let e = 0; e <= budget + 1e-9; e += xStep) {
    out += `<text x="${x(e)}" y="${height - 8}" text-anchor="middle">${fmtInt.format(e)}</text>`;
  }
  out += `<line x1="${M.l}" x2="${M.l + pw}" y1="${M.t + ph}" y2="${M.t + ph}" stroke="var(--axis)"/>`;
  out += `<text x="${M.l + pw}" y="${height - 8}" text-anchor="start" dx="26">episode</text>`;
  return { W, pw, ph, x, y, out };
}

function polyline(values, x, y, stepped = false) {
  if (!values.length) return "";
  let d = `M${x(1).toFixed(1)},${y(values[0]).toFixed(1)}`;
  for (let i = 1; i < values.length; i++) {
    const px = x(i + 1).toFixed(1);
    d += stepped ? `H${px}V${y(values[i]).toFixed(1)}` : `L${px},${y(values[i]).toFixed(1)}`;
  }
  return d;
}

const charts = {};
function renderCharts() {
  const tr = ui.trainer;
  const budget = tr.episodes;
  const returns = tr.history.return;
  const ma = G.rolling(returns, MA_WINDOW);

  const signedTick = (t) => (t > 0 ? `+${t}` : String(t));
  const ticksFor = (lo, hi) => {
    const step = niceStep(hi - lo, 5);
    const ticks = [];
    for (let t = Math.ceil(lo / step) * step; t <= hi; t += step) ticks.push(t);
    return ticks;
  };
  const half = Math.max(1, Math.round(budget * G.DEFAULT_CONFIG.epsDecayFraction));
  const marks = (c) =>
    `<line x1="${c.x(half)}" x2="${c.x(half)}" y1="${M.t}" y2="${M.t + c.ph}" stroke="var(--axis)" stroke-dasharray="3 3"/>`
    + `<text x="${c.x(half) + 5}" y="${M.t + c.ph - 6}">epsilon reaches 0.01</text>`
    + `<line x1="${M.l}" x2="${M.l + c.pw}" y1="${c.y(3)}" y2="${c.y(3)}" stroke="var(--ink-2)" stroke-dasharray="5 4"/>`
    + `<text x="${M.l + c.pw + 6}" y="${c.y(3) + 4}">best possible, +3</text>`;

  // 1. Cumulative reward per episode. The y-range only grows, so the chart does not jump around while training.
  const minRet = returns.length ? Math.min(...returns) : -100;
  charts.retLo = Math.min(charts.retLo ?? -100, Math.floor(minRet / 50) * 50);
  const r = chartFrame($("chart-return"), 210, budget, charts.retLo, 10, ticksFor(charts.retLo, 10), signedTick);
  $("chart-return").innerHTML = r.out + marks(r)
    + `<path d="${polyline(returns, r.x, r.y)}" fill="none" stroke="var(--series)" stroke-width="1.25" stroke-linejoin="round"/>`
    + `<g class="hover"></g>`;
  charts.ret = r;

  // 2. Moving average reward over 100 episodes.
  const minMa = ma.length ? Math.min(...ma) : -100;
  charts.maLo = Math.min(charts.maLo ?? -100, Math.floor(minMa / 20) * 20);
  const m = chartFrame($("chart-ma"), 210, budget, charts.maLo, 10, ticksFor(charts.maLo, 10), signedTick);
  $("chart-ma").innerHTML = m.out + marks(m)
    + `<path d="${polyline(ma, m.x, m.y)}" fill="none" stroke="var(--series)" stroke-width="2" stroke-linejoin="round"/>`
    + `<g class="hover"></g>`;
  charts.ma = { ...m, ma };

  let out;

  // Greedy evaluation steps.
  const steps = tr.evals.steps;
  const s = chartFrame($("chart-steps"), 170, budget, 0, 52, [0, 10, 20, 30, 40, 50]);
  out = s.out;
  out += `<line x1="${M.l}" x2="${M.l + s.pw}" y1="${s.y(8)}" y2="${s.y(8)}" stroke="var(--ink-2)" stroke-dasharray="5 4"/>`;
  out += `<text x="${M.l + s.pw + 6}" y="${s.y(8) + 4}">shortest path, 8</text>`;
  out += `<text x="${M.l + s.pw + 6}" y="${s.y(50) + 4}">cut off, 50</text>`;
  out += `<path d="${polyline(steps, s.x, s.y, true)}" fill="none" stroke="var(--series)" stroke-width="2" stroke-linejoin="round"/>`;
  out += `<g class="hover"></g>`;
  $("chart-steps").innerHTML = out;
  charts.steps = s;
  ui.dirtyCharts = false;
  renderHover();
}

function renderHover() {
  const e = ui.hoverEpisode;
  const tr = ui.trainer;
  for (const [id, key] of [["chart-return", "ret"], ["chart-ma", "ma"], ["chart-steps", "steps"]]) {
    const g = $(id).querySelector(".hover");
    const c = charts[key];
    if (!g || !c) continue;
    if (e === null || e < 1 || e > tr.episode) {
      g.innerHTML = "";
      continue;
    }
    const x = c.x(e);
    let out = `<line x1="${x}" x2="${x}" y1="${M.t}" y2="${M.t + c.ph}" stroke="var(--ink-2)" stroke-width="1"/>`;
    const dot = (v, fill) => `<circle cx="${x}" cy="${c.y(v)}" r="4.5" fill="${fill}" stroke="var(--surface)" stroke-width="2"/>`;
    if (key === "ret") out += dot(tr.history.return[e - 1], "var(--series)");
    else if (key === "ma") out += dot(c.ma[e - 1], "var(--series)");
    else out += dot(tr.evals.steps[e - 1], "var(--series)");
    g.innerHTML = out;
  }
}

function chartHover(ev) {
  const svg = ev.currentTarget;
  const c = { "chart-return": charts.ret, "chart-ma": charts.ma, "chart-steps": charts.steps }[svg.id];
  const tr = ui.trainer;
  if (!c || tr.episode === 0) return hideTooltip();
  const rect = svg.getBoundingClientRect();
  const px = ((ev.clientX - rect.left) / rect.width) * c.W;
  const e = Math.round(((px - M.l) / c.pw) * tr.episodes);
  if (e < 1 || e > tr.episode) {
    ui.hoverEpisode = null;
    renderHover();
    return hideTooltip();
  }
  ui.hoverEpisode = e;
  renderHover();
  const i = e - 1;
  const ret = tr.history.return[i];
  const evalSteps = tr.evals.steps[i];
  showTooltip(ev, `
    <b>Episode ${fmtInt.format(e)}</b>
    <table>
      <tr><td class="muted">total reward</td><td>${signed(ret, 0)}</td></tr>
      <tr><td class="muted">steps</td><td>${tr.history.steps[i]}, ${tr.history.reachedGoal[i] ? "reached G" : "cut off at 50"}</td></tr>
      <tr><td class="muted">obstacle hits, off-grid moves</td><td>${tr.history.obstacleHits[i]}, ${tr.history.offGridHits[i]}</td></tr>
      <tr><td class="muted">100-episode average</td><td>${signed(charts.ma.ma[i], 2)}</td></tr>
      <tr><td class="muted">epsilon</td><td>${tr.history.epsilon[i].toFixed(3)}</td></tr>
      <tr><td class="muted">greedy steps from S</td><td>${tr.evals.reachedGoal[i] ? evalSteps : "50, cut off"}</td></tr>
    </table>`);
}

// ---------- tiles, status, tables ----------

const TILES = [
  ["episode", "Episodes trained"],
  ["epsilon", "Exploration rate, epsilon"],
  ["avg", "Average return, last 100 episodes"],
  ["path", "Greedy path from S"],
  ["cells", "Cells with a shortest-path move"],
  ["verr", "Value error vs value iteration"],
];
function buildTiles() {
  $("tiles").innerHTML = TILES.map(([k, label]) =>
    `<div class="tile"><div class="label">${label}</div><div class="value" id="t-${k}"></div><div class="note" id="n-${k}"></div></div>`,
  ).join("");
}

function signed(v, digits) {
  const s = v.toFixed(digits);
  return v > 0 && s !== (0).toFixed(digits) ? `+${s}` : s.replace(/^-(0\.?0*)$/, "$1");
}

function fmtError(v) {
  if (v >= 0.1) return v.toFixed(2);
  if (v >= 0.0001) return v.toPrecision(2);
  return v.toExponential(1);
}

function renderTiles() {
  const tr = ui.trainer;
  const n = tr.episode;
  const set = (k, value, note) => {
    $(`t-${k}`).textContent = value;
    $(`n-${k}`).textContent = note;
  };
  set("episode", fmtInt.format(n), `of ${fmtInt.format(tr.episodes)}`);
  const eps = tr.current ? tr.current.epsilon : tr.agent.epsilon(Math.min(n, tr.episodes), tr.episodes);
  set("epsilon", eps.toFixed(2), "chance of a random move");
  const recent = tr.history.return.slice(-MA_WINDOW);
  set("avg", recent.length ? signed(recent.reduce((a, b) => a + b, 0) / recent.length, 2) : "none yet", "the best possible is +3");
  const g = G.greedyEpisode(tr.agent);
  let pathNote = "cut off at 50 steps";
  if (g.reachedGoal && g.steps === dist[G.START_STATE]) {
    // First episode after which every evaluation found the shortest path (optimal_from_episode in Python).
    let since = n;
    while (since > 0 && tr.evals.reachedGoal[since - 1] && tr.evals.steps[since - 1] === g.steps) since -= 1;
    pathNote = `return ${signed(g.return, 0)}; optimal since episode ${fmtInt.format(since + 1)}`;
  } else if (g.reachedGoal) {
    pathNote = `return ${signed(g.return, 0)}; the shortest is 8`;
  }
  set("path", g.reachedGoal ? `${g.steps} steps` : "no path", pathNote);
  const rep = ui.report;
  set("cells", `${rep.optimalActions} of ${rep.cells}`, "greedy move matches the optimum");
  set("verr", fmtError(rep.valueErrorMean), "mean |max Q - V*| over 21 cells");
}

const EVENT_TEXT = {
  move: (t) => `moved ${G.ACTION_NAMES[t.action]} to ${cellName(t.next)}, reward -1`,
  obstacle: (t) => `tried ${G.ACTION_NAMES[t.action]} into an obstacle and stayed at ${cellName(t.next)}, reward -5`,
  off_grid: (t) => `tried ${G.ACTION_NAMES[t.action]} off the grid and stayed at ${cellName(t.next)}, reward -5`,
  goal: (t) => `moved ${G.ACTION_NAMES[t.action]} onto G, reward +10`,
};
const cellName = (s) => `(${G.toCell(s).join(", ")})`;

function setStatus(html) {
  $("status").innerHTML = html;
}

function renderStatus() {
  const tr = ui.trainer;
  if (ui.greedyRun) {
    const run = ui.greedyRun;
    const total = run.rewards.slice(0, run.index).reduce((a, b) => a + b, 0);
    if (run.index < run.path.length - 1) {
      setStatus(`Greedy agent from ${cellName(run.path[0])}: step ${run.index}, return so far ${signed(total, 0)}.`);
    } else if (run.reachedGoal) {
      const best = dist[run.path[0]];
      setStatus(`Greedy agent from ${cellName(run.path[0])} reached G in <b>${run.index} steps</b>, return <b>${signed(total, 0)}</b>. `
        + `The shortest possible is ${best} step${best === 1 ? "" : "s"}${run.index === best ? ", so this is an optimal path." : "."}`);
    } else {
      setStatus(`Greedy agent from ${cellName(run.path[0])} did not reach G and was cut off at 50 steps (return ${signed(total, 0)}). Train it more.`);
    }
    return;
  }
  const t = ui.lastStep;
  if (t && (ui.running || !t.finished) && tr.current) {
    setStatus(`Episode ${fmtInt.format(t.episode + 1)}, step ${t.stepInEpisode}: ${EVENT_TEXT[t.event](t)}. `
      + `Return so far ${signed(t.total, 0)}, epsilon ${tr.current.epsilon.toFixed(2)}.`);
  } else if (tr.done) {
    const g = G.greedyEpisode(tr.agent);
    setStatus(`Finished ${fmtInt.format(tr.episodes)} episodes. The greedy agent from S `
      + (g.reachedGoal ? `takes <b>${g.steps} steps</b> for a return of <b>${signed(g.return, 0)}</b>.` : "does not reach G.")
      + ` Press <b>Run greedy agent</b> to watch it.`);
  } else if (tr.episode > 0 && tr.lastEpisode) {
    const e = tr.lastEpisode;
    setStatus(`Episode ${fmtInt.format(tr.episode)} ended after ${e.steps} steps with return ${signed(e.total, 0)}`
      + `${tr.history.reachedGoal[tr.episode - 1] ? " at G" : ", cut off at 50 steps"}.`
      + (ui.running ? "" : " Press <b>Resume</b> to keep training."));
  } else {
    setStatus("The Q-table starts at 0, so every action looks the same. Press <b>Train</b> to start.");
  }
}

function renderPyRef() {
  const b = ui.trainer.episodes;
  const p = PYTHON_RESULTS[b];
  if (!p) {
    $("pyref").textContent = "";
    return;
  }
  const facts = [`the greedy agent gets from S to G in ${p.reached} of 10 seeds`];
  if (p.optFrom) facts.push(`its path is optimal from episode ${p.optFrom}`);
  facts.push(p.ma ? `the 100-episode average first reaches 2.5 around episode ${fmtInt.format(p.ma)}` : "the average return never reaches 2.5");
  facts.push(`${p.allOpt} of 10 seeds pick a shortest-path move in all 21 cells`, `mean value error ${p.valueError}`);
  $("pyref").innerHTML = `The Python version with ${fmtInt.format(b)} episodes (10 seeds): ${facts.join("; ")}. `
    + "A seed here does not repeat the Python run with the same number, because the browser uses a different random number generator.";
}

function renderQTable() {
  if (!$("qtable-details").open) return;
  const q = ui.trainer.agent.q;
  let html = "<thead><tr><th>cell</th>" + G.ACTION_NAMES.map((a) => `<th>${a}</th>`).join("") + "<th>greedy</th><th>V* (value iteration)</th></tr></thead><tbody>";
  for (const s of G.POLICY_STATES) {
    const a = ui.trainer.agent.greedy(s);
    html += `<tr><td>${cellName(s)}</td>`;
    for (let k = 0; k < G.N_ACTIONS; k++) html += `<td class="${k === a ? "best" : ""}">${q[s * G.N_ACTIONS + k].toFixed(3)}</td>`;
    html += `<td>${G.ACTION_NAMES[a]}${optimalSets[s].has(a) ? "" : " (!)"}</td><td>${G.rowMax(qStar, s).toFixed(3)}</td></tr>`;
  }
  $("qtable").innerHTML = html + "</tbody>";
}

// ---------- episode log ----------

/** Mean reward of the last 100 finished episodes up to episode index i (fewer at the start). */
function movingAverageAt(returns, i) {
  const lo = Math.max(0, i + 1 - MA_WINDOW);
  let sum = 0;
  for (let k = lo; k <= i; k++) sum += returns[k];
  return sum / (i + 1 - lo);
}

function logRow(i) {
  const tr = ui.trainer;
  const h = tr.history;
  const shortest = dist[G.START_STATE];
  const evalSteps = tr.evals.steps[i];
  const test = tr.evals.reachedGoal[i] ? `${evalSteps} steps${evalSteps === shortest ? " (shortest)" : ""}` : "cut off at 50";
  const ended = h.reachedGoal[i] ? "reached G" : "cut off at 50";
  return `<tr><td>${fmtInt.format(i + 1)}</td><td>${h.steps[i]}</td><td>${signed(h.return[i], 0)}</td>`
    + `<td${h.reachedGoal[i] ? "" : ' class="cut"'}>${ended}</td><td>${h.obstacleHits[i]}</td><td>${h.offGridHits[i]}</td>`
    + `<td>${h.epsilon[i].toFixed(3)}</td><td>${signed(movingAverageAt(h.return, i), 2)}</td>`
    + `<td${tr.evals.reachedGoal[i] ? "" : ' class="cut"'}>${test}</td></tr>`;
}

function renderLog() {
  const tr = ui.trainer;
  const h = tr.history;
  if (tr.episode > ui.logCount) {
    // Add only the episodes finished since the last frame, newest on top.
    const rows = [];
    for (let i = ui.logCount; i < tr.episode; i++) {
      rows.push(logRow(i));
      if (h.reachedGoal[i]) ui.logReached += 1;
    }
    $("log-rows").insertAdjacentHTML("afterbegin", rows.reverse().join(""));
    ui.logCount = tr.episode;
  }
  const c = tr.current;
  $("log-live").innerHTML = c
    ? `<tr class="live"><td>${fmtInt.format(tr.episode + 1)}</td><td>${c.steps}</td><td>${signed(c.total, 0)}</td>`
      + `<td>in progress</td><td>${c.obstacleHits}</td><td>${c.offGridHits}</td><td>${c.epsilon.toFixed(3)}</td><td></td><td></td></tr>`
    : "";
  const n = ui.logCount;
  if (n === 0) {
    $("log-summary").textContent = c ? "Episode 1 is in progress." : "No episodes yet. Press Train or +1 episode.";
    return;
  }
  const pct = Math.round((100 * ui.logReached) / n);
  $("log-summary").textContent = `${fmtInt.format(n)} of ${fmtInt.format(tr.episodes)} episodes finished: `
    + `${fmtInt.format(ui.logReached)} reached G (${pct}%), ${fmtInt.format(n - ui.logReached)} were cut off at 50 steps. `
    + `Last episode: ${h.steps[n - 1]} steps, total reward ${signed(h.return[n - 1], 0)}.`;
}

function downloadCsv() {
  const tr = ui.trainer;
  const h = tr.history;
  const lines = ["episode,steps,total_reward,reached_goal,obstacle_hits,off_grid_moves,epsilon,moving_average_100,greedy_test_steps,greedy_test_reached_goal"];
  for (let i = 0; i < tr.episode; i++) {
    lines.push([i + 1, h.steps[i], h.return[i], h.reachedGoal[i], h.obstacleHits[i], h.offGridHits[i], h.epsilon[i].toFixed(6),
      movingAverageAt(h.return, i).toFixed(4), tr.evals.steps[i], tr.evals.reachedGoal[i]].join(","));
  }
  const url = URL.createObjectURL(new Blob([lines.join("\n") + "\n"], { type: "text/csv" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = `gridworld-episodes-${tr.episodes}-seed${tr.seed}.csv`;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function renderLegends() {
  const sw = (svg) => `<svg width="22" height="16" viewBox="0 0 22 16" aria-hidden="true">${svg}</svg>`;
  $("grid-legend").innerHTML = [
    [sw(`<circle cx="11" cy="8" r="7" fill="var(--surface)" stroke="var(--border)"/><path d="${ARROW}" transform="translate(11,8) scale(0.6)" fill="var(--ink)"/>`), "greedy action"],
    [sw(`<circle cx="11" cy="8" r="7" fill="var(--ink)"/><text x="11" y="12" text-anchor="middle" font-size="10" font-weight="700" fill="var(--surface)">!</text>`), "not a shortest-path move"],
    [sw(`<line x1="2" y1="8" x2="20" y2="8" stroke="var(--ink)" stroke-width="2.5" stroke-linecap="round"/>`), "greedy path"],
    [sw(`<circle cx="11" cy="8" r="6" fill="var(--ink)" stroke="var(--surface)" stroke-width="2"/>`), "agent"],
    [sw(`<rect x="3" y="1" width="16" height="14" fill="var(--obstacle)"/><rect x="3" y="1" width="16" height="14" fill="url(#hatch)"/>`), "obstacle"],
  ].map(([icon, label]) => `<span class="key">${icon}${label}</span>`).join("");
  const stops = [];
  for (let i = 0; i <= 10; i++) stops.push(`${qColor(-Q_SCALE + (2 * Q_SCALE * i) / 10)} ${i * 10}%`);
  $("scale-bar").style.background = `linear-gradient(to right, ${stops.join(", ")})`;
}

// ---------- tooltips ----------

function showTooltip(ev, html) {
  const tip = $("tooltip");
  tip.innerHTML = html;
  tip.hidden = false;
  const pad = 14;
  const w = tip.offsetWidth;
  const h = tip.offsetHeight;
  let x = ev.clientX + pad;
  let y = ev.clientY + pad;
  if (x + w > window.innerWidth - 8) x = ev.clientX - w - pad;
  if (y + h > window.innerHeight - 8) y = ev.clientY - h - pad;
  tip.style.left = `${Math.max(8, x)}px`;
  tip.style.top = `${Math.max(8, y)}px`;
}
function hideTooltip() {
  $("tooltip").hidden = true;
}

function gridHover(ev) {
  const cell = ev.target.closest(".cell");
  if (!cell) return hideTooltip();
  const s = Number(cell.dataset.s);
  if (G.isObstacle(s)) return showTooltip(ev, `<b>Obstacle ${cellName(s)}</b><br><span class="muted">Moving into it costs -5 and the agent stays where it was.</span>`);
  if (s === G.GOAL_STATE) return showTooltip(ev, `<b>Goal ${cellName(s)}</b><br><span class="muted">The move onto it earns +10 and ends the episode.</span>`);
  const q = ui.trainer.agent.q;
  const a = ui.trainer.agent.greedy(s);
  const rows = G.ACTION_NAMES.map((name, k) => {
    const mark = optimalSets[s].has(k) ? "optimal" : "";
    return `<tr><td class="muted">${name}</td><td${k === a ? ' style="font-weight:700"' : ""}>${q[s * G.N_ACTIONS + k].toFixed(3)}</td>`
      + `<td class="muted">${qStar[s * G.N_ACTIONS + k].toFixed(3)}</td><td class="muted">${mark}</td></tr>`;
  }).join("");
  showTooltip(ev, `<b>Cell ${cellName(s)}</b>, ${dist[s]} moves from G
    <table><tr><td></td><td class="muted">Q</td><td class="muted">Q*</td><td></td></tr>${rows}</table>
    <span class="muted">Greedy picks ${G.ACTION_NAMES[a]}${rowAllEqual(q, s) ? " (all four tie, so the first)" : ""}. Click to run it from here.</span>`);
}

// ---------- the loop ----------

function newTrainer() {
  stopLoop();
  ui.running = false;
  ui.greedyRun = null;
  ui.lastStep = null;
  ui.hoverEpisode = null;
  charts.retLo = undefined;
  charts.maLo = undefined;
  ui.logCount = 0;
  ui.logReached = 0;
  $("log-rows").innerHTML = "";
  $("log-live").innerHTML = "";
  const budget = Number($("budget").value);
  const seed = Math.max(0, Math.floor(Number($("seed").value) || 0));
  ui.trainer = new G.Trainer(budget, seed);
  ui.runUntil = 0;
  renderAll();
}

function trainingTick(dt) {
  const tr = ui.trainer;
  const mode = $("speed").value;
  const before = tr.episode;
  const stepOnce = () => {
    if (tr.episode >= ui.runUntil) return false;
    ui.lastStep = tr.step();
    return true;
  };
  const runEpisodes = (k) => {
    for (let i = 0; i < k && tr.episode < ui.runUntil; i++) {
      tr.runEpisode();
    }
    ui.lastStep = null;
  };
  if (mode === "watch") {
    ui.acc += dt;
    let n = 0;
    while (ui.acc >= WATCH_STEP_MS && n < 4) {
      ui.acc -= WATCH_STEP_MS;
      n += 1;
      if (!stepOnce()) break;
    }
  } else if (mode === "auto") {
    // A few steps per frame for the first 25 episodes, while the agent finds the goal,
    // then more and more episodes per frame.
    if (tr.episode < 25) for (let i = 0; i < 3; i++) stepOnce();
    else runEpisodes(Math.floor(tr.episode / 25));
  } else if (mode === "episode") {
    if (tr.current) while (tr.current && stepOnce());
    else runEpisodes(1);
  } else {
    runEpisodes(250);
  }
  if (tr.episode !== before) ui.dirtyCharts = true;
  if (tr.episode >= ui.runUntil && !tr.current) {
    ui.running = false;
    if (ui.lastStep && ui.lastStep.finished) ui.lastStep = null;
  }
}

function greedyTick(dt) {
  const run = ui.greedyRun;
  run.acc += dt;
  while (run.acc >= GREEDY_STEP_MS && run.index < run.path.length - 1) {
    run.acc -= GREEDY_STEP_MS;
    run.index += 1;
  }
  if (run.index >= run.path.length - 1) run.finishedAt ??= performance.now();
}

function frame(ts) {
  const dt = Math.min(500, ts - (ui.lastTs || ts)); // background tabs get few frames
  ui.lastTs = ts;
  if (ui.greedyRun && !ui.greedyRun.finishedAt) greedyTick(dt);
  else if (ui.running) trainingTick(dt);
  document.body.classList.toggle("no-anim", ui.running && $("speed").value !== "watch");
  renderAll();
  const busy = ui.running || (ui.greedyRun && !ui.greedyRun.finishedAt);
  ui.raf = busy ? requestAnimationFrame(frame) : 0;
  if (!busy) ui.lastTs = 0;
}

function startLoop() {
  if (!ui.raf) {
    ui.lastTs = 0;
    ui.raf = requestAnimationFrame(frame);
  }
}
function stopLoop() {
  if (ui.raf) cancelAnimationFrame(ui.raf);
  ui.raf = 0;
}

function renderAll() {
  ui.report = G.policyReport(ui.trainer.agent, qStar, optimalSets, dist);
  renderGrid();
  if (ui.dirtyCharts) renderCharts();
  renderTiles();
  renderLog();
  renderStatus();
  renderQTable();
  renderButtons();
}

function renderButtons() {
  const tr = ui.trainer;
  if (!ui.running && ui.oneEpisodeSpeed) {
    // A "+1 episode" run is over: go back to the speed the user had picked.
    $("speed").value = ui.oneEpisodeSpeed;
    ui.oneEpisodeSpeed = null;
  }
  const training = ui.running && ui.runUntil === tr.episodes;
  $("train").textContent = training ? "Pause" : tr.episode > 0 && !tr.done ? "Resume" : "Train";
  $("train").disabled = tr.done;
  $("one").disabled = tr.done || ui.running;
  $("greedy").disabled = ui.running;
  $("csv").disabled = tr.episode === 0;
}

function train() {
  const tr = ui.trainer;
  if (ui.running) {
    ui.running = false; // pause; an episode in progress stays in progress
    renderAll();
    return;
  }
  ui.greedyRun = null;
  ui.runUntil = tr.episodes;
  ui.running = true;
  startLoop();
}

function oneEpisode() {
  const tr = ui.trainer;
  if (tr.done || ui.running) return;
  ui.greedyRun = null;
  ui.runUntil = tr.episode + 1;
  ui.running = true;
  if ($("speed").value === "max" || $("speed").value === "auto") {
    // Show this one step by step: it is a single episode.
    ui.oneEpisodeSpeed = $("speed").value;
    $("speed").value = "watch";
  }
  startLoop();
}

function runGreedy(start = ui.selected) {
  if (ui.running) return;
  const g = G.greedyEpisode(ui.trainer.agent, start);
  const rewards = [];
  for (let i = 0; i < g.path.length - 1; i++) {
    const s = g.path[i];
    rewards.push(G.transition(s, ui.trainer.agent.greedy(s)).reward);
  }
  ui.lastStep = null;
  ui.greedyRun = { path: g.path, rewards, index: 0, acc: 0, reachedGoal: g.reachedGoal, finishedAt: null };
  startLoop();
}

// ---------- wiring ----------

function init() {
  readColors();
  buildGrid();
  buildTiles();
  renderLegends();
  $("budget").addEventListener("change", () => { newTrainer(); renderPyRef(); });
  $("seed").addEventListener("change", newTrainer);
  $("speed").addEventListener("change", () => { ui.oneEpisodeSpeed = null; });
  $("train").addEventListener("click", train);
  $("one").addEventListener("click", oneEpisode);
  $("reset").addEventListener("click", newTrainer);
  $("greedy").addEventListener("click", () => runGreedy());
  $("csv").addEventListener("click", downloadCsv);

  const grid = $("grid");
  grid.addEventListener("pointermove", gridHover);
  grid.addEventListener("pointerleave", hideTooltip);
  const pick = (target) => {
    const cell = target.closest(".cell");
    if (!cell || cell.classList.contains("blocked")) return;
    ui.selected = Number(cell.dataset.s);
    ui.greedyRun = null;
    if (!ui.running) runGreedy(ui.selected);
    else renderAll();
  };
  grid.addEventListener("click", (ev) => pick(ev.target));
  grid.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      pick(ev.target);
    }
  });
  for (const id of ["chart-return", "chart-ma", "chart-steps"]) {
    $(id).addEventListener("pointermove", chartHover);
    $(id).addEventListener("pointerleave", () => { ui.hoverEpisode = null; renderHover(); hideTooltip(); });
  }
  $("qtable-details").addEventListener("toggle", renderQTable);
  new ResizeObserver(() => { ui.dirtyCharts = true; renderAll(); }).observe($("chart-return"));
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    readColors();
    renderLegends();
    ui.dirtyCharts = true;
    renderAll();
  });

  newTrainer();
  renderPyRef();
}

init();
