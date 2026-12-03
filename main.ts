import * as fs from "node:fs";
import * as path from "node:path";

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR || "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || "/output";

// Work budget: counted line-DP evaluations only. Never the clock.
let WORK = 0;
let WORK_LIMIT = Number(process.env.MAKEFUN_WORK_LIMIT || 1200000);
let STAT_BRANCHES = 0;
let STAT_PROBES = 0;

const MAXN = 80;
const MAXK = 80;
const F = new Float64Array((MAXN + 1) * (MAXK + 1));
const B = new Float64Array((MAXN + 1) * (MAXK + 1));
const FILLED = new Float64Array(MAXN);
const EMPTYC = new Float64Array(MAXN);
const RUN = new Int32Array(MAXN + 1);
const FORCED = new Int8Array(MAXN);
const FRAC = new Float64Array(MAXN);
export { FORCED, FRAC };

// Line DP: forward/backward placement counting over cut positions.
// cells: Int8Array n, -1 unknown / 0 empty / 1 filled. clues: number[k].
// Writes FORCED (per cell: -1 unknown, 0 empty, 1 filled) and FRAC (fill
// fraction for unknown cells). Returns total placement count, 0 if invalid.
// Forced cells are exact: FILLED is a sum of positive terms only (0 iff no
// placement covers the cell), EMPTYC likewise (0 iff no placement leaves
// the cell empty). No subtraction anywhere in the forced derivation.
export function lineSolve(n, cells, clues, k) {
  WORK++;
  const W = k + 1;
  let r = 0;
  for (let i = n - 1; i >= 0; i--) { if (cells[i] !== 0) r++; else r = 0; RUN[i] = r; }
  RUN[n] = 0;
  const size = (n + 1) * W;
  F.fill(0, 0, size);
  B.fill(0, 0, size);
  F[0] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * W, nb = base + W;
    if (cells[i] !== 1) {
      for (let b = 0; b <= k; b++) { const v = F[base + b]; if (v !== 0) F[nb + b] += v; }
    }
    const ri = RUN[i];
    if (ri > 0) {
      for (let b = 0; b < k; b++) {
        const v = F[base + b];
        if (v === 0) continue;
        const L = clues[b];
        if (ri < L) continue;
        const e = i + L;
        if (e === n) F[e * W + b + 1] += v;
        else if (cells[e] !== 1) F[(e + 1) * W + b + 1] += v;
      }
    }
  }
  const total = F[n * W + k];
  if (total === 0) return 0;
  B[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * W, nb = base + W;
    if (cells[i] !== 1) {
      for (let b = 0; b <= k; b++) { const v = B[nb + b]; if (v !== 0) B[base + b] += v; }
    }
    const ri = RUN[i];
    if (ri > 0) {
      for (let b = 0; b < k; b++) {
        const L = clues[b];
        if (ri < L) continue;
        const e = i + L;
        if (e === n) { if (b + 1 === k) B[base + b] += 1; }
        else if (cells[e] !== 1) { const v = B[(e + 1) * W + b + 1]; if (v !== 0) B[base + b] += v; }
      }
    }
  }
  FILLED.fill(0, 0, n);
  for (let b = 0; b < k; b++) {
    const L = clues[b];
    for (let s = 0; s + L <= n; s++) {
      const v = F[s * W + b];
      if (v === 0) continue;
      if (RUN[s] < L) continue;
      const e = s + L;
      let suf = 0;
      if (e === n) suf = (b + 1 === k) ? 1 : 0;
      else if (cells[e] !== 1) suf = B[(e + 1) * W + b + 1];
      if (suf === 0) continue;
      const w = v * suf;
      for (let c = s; c < e; c++) FILLED[c] += w;
    }
  }
  EMPTYC.fill(0, 0, n);
  for (let c = 0; c < n; c++) {
    const bBase = (c + 1) * W;
    let ec = 0;
    for (let b = 0; b <= k; b++) {
      let pre = F[c * W + b];
      if (b >= 1) {
        const L = clues[b - 1];
        const s = c - L;
        if (s >= 0 && RUN[s] >= L) pre += F[s * W + b - 1];
      }
      const suf = B[bBase + b];
      if (pre !== 0 && suf !== 0) ec += pre * suf;
    }
    EMPTYC[c] = ec;
  }
  for (let c = 0; c < n; c++) {
    if (cells[c] !== -1) { FORCED[c] = cells[c]; FRAC[c] = cells[c]; }
    else if (FILLED[c] === 0) { FORCED[c] = 0; FRAC[c] = 0; }
    else if (EMPTYC[c] === 0) { FORCED[c] = 1; FRAC[c] = 1; }
    else { FORCED[c] = -1; FRAC[c] = FILLED[c] / total; }
  }
  return total;
}

function parsePuzzle(dir) {
  const lines = fs.readFileSync(path.join(dir, "puzzle.txt"), "utf8").trim().split(/\n/);
  const parts = lines[0].trim().split(/\s+/);
  const W = Number(parts[0]), H = Number(parts[1]);
  const rows = [], cols = [];
  for (let i = 0; i < H; i++) {
    const s = lines[1 + i].trim();
    rows.push(s === "0" ? [] : s.split(/\s+/).map(Number));
  }
  for (let i = 0; i < W; i++) {
    const s = lines[1 + H + i].trim();
    cols.push(s === "0" ? [] : s.split(/\s+/).map(Number));
  }
  return { W, H, rows, cols };
}

function runsOf(arr, n) {
  const out = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (arr[i] === 1) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function verifyGrid(p, g) {
  for (let r = 0; r < p.H; r++) {
    const row = new Int8Array(p.W);
    for (let c = 0; c < p.W; c++) row[c] = g[r * p.W + c];
    const a = runsOf(row, p.W), b = p.rows[r];
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  }
  for (let c = 0; c < p.W; c++) {
    const col = new Int8Array(p.H);
    for (let r = 0; r < p.H; r++) col[r] = g[r * p.W + c];
    const a = runsOf(col, p.H), b = p.cols[c];
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  }
  return true;
}

function solveOne(p, cap) {
  const W = p.W, H = p.H, N = W * H;
  const rows = p.rows, cols = p.cols;
  const startWork = WORK;
  const limit = Math.min(startWork + cap, WORK_LIMIT);
  const lineTotal = new Float64Array(H + W);
  const fracStore = new Float64Array((H + W) * MAXN);
  const lineCells = new Int8Array(MAXN);
  const allSeeds = [];
  for (let i = 0; i < H + W; i++) allSeeds.push(i);
  let best = new Int8Array(N).fill(-1);
  let bestUnknown = N;
  let solved = null;

  function countUnknown(g) {
    let u = 0;
    for (let i = 0; i < N; i++) if (g[i] === -1) u++;
    return u;
  }
  function noteBest(g) {
    const u = countUnknown(g);
    if (u < bestUnknown) { bestUnknown = u; best.set(g); }
    return u;
  }
  function solveLineAt(g, li, cache) {
    let n, clues, k;
    if (li < H) {
      n = W; clues = rows[li];
      for (let c = 0; c < W; c++) lineCells[c] = g[li * W + c];
    } else {
      const ci = li - H;
      n = H; clues = cols[ci];
      for (let r = 0; r < H; r++) lineCells[r] = g[r * W + ci];
    }
    k = clues.length;
    const total = lineSolve(n, lineCells, clues, k);
    if (cache) {
      lineTotal[li] = total;
      const base = li * MAXN;
      for (let i = 0; i < n; i++) fracStore[base + i] = FRAC[i];
    }
    return total;
  }
  // Queue propagation. Returns {ok, set, over}. Seeds are line indices.
  function propagate(g, seeds, cache) {
    const inQ = new Uint8Array(H + W);
    const q = [];
    for (const s of seeds) { if (!inQ[s]) { inQ[s] = 1; q.push(s); } }
    let qi = 0, setCount = 0;
    while (qi < q.length) {
      const li = q[qi++]; inQ[li] = 0;
      const total = solveLineAt(g, li, cache);
      if (total === 0) return { ok: false, set: setCount, over: false };
      const isRow = li < H;
      const n = isRow ? W : H;
      for (let i = 0; i < n; i++) {
        const f = FORCED[i];
        if (f === -1) continue;
        const pos = isRow ? li * W + i : i * W + (li - H);
        const cur = g[pos];
        if (cur === -1) {
          g[pos] = f; setCount++;
          const cross = isRow ? H + i : i;
          if (!inQ[cross]) { inQ[cross] = 1; q.push(cross); }
        } else if (cur !== f) return { ok: false, set: setCount, over: false };
      }
      if (WORK > limit) return { ok: false, set: setCount, over: true };
    }
    return { ok: true, set: setCount, over: false };
  }
  // Full probing at a stalled node. Returns {status, cell, gainF, gainE, seeds}.
  // status: 'contra' | 'forced' | 'stalled' | 'over'. All cells forced by
  // probing the base grid are applied at once (each is a valid deduction
  // from the base grid, so batching them is sound) and the caller
  // re-propagates once from their rows+columns.
  function probe(g) {
    const cand = [];
    for (let li = 0; li < H + W; li++) {
      const isRow = li < H, n = isRow ? W : H;
      let unk = 0;
      for (let i = 0; i < n; i++) {
        const pos = isRow ? li * W + i : i * W + (li - H);
        if (g[pos] === -1) unk++;
      }
      if (unk > 0) cand.push([lineTotal[li], li]);
    }
    cand.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]));
    const K = (H + W <= 12) ? cand.length : 5;
    let bestCell = -1, bestGain = -1, bestF = 0, bestE = 0, bestMarg = 2;
    let probed = 0;
    const forces = [];
    for (let ci = 0; ci < K && ci < cand.length; ci++) {
      const li = cand[ci][1];
      const isRow = li < H, n = isRow ? W : H;
      const liIdx = isRow ? li : li - H;
      for (let i = 0; i < n; i++) {
        const pos = isRow ? li * W + i : i * W + liIdx;
        if (g[pos] !== -1) continue;
        if (WORK > limit || probed >= 400) break;
        probed++;
        STAT_PROBES++;
        const r = (pos / W) | 0, c = pos % W;
        let contraF = false, gainF = 0, contraE = false, gainE = 0;
        const g2 = g.slice(); g2[pos] = 1;
        let pr = propagate(g2, [r, H + c], false);
        if (!pr.ok) { if (pr.over) return { status: "over" }; contraF = true; }
        else gainF = pr.set;
        const g3 = g.slice(); g3[pos] = 0;
        pr = propagate(g3, [r, H + c], false);
        if (!pr.ok) { if (pr.over) return { status: "over" }; contraE = true; }
        else gainE = pr.set;
        if (contraF && contraE) return { status: "contra" };
        if (contraF) { forces.push([pos, 0]); continue; }
        if (contraE) { forces.push([pos, 1]); continue; }
        const gm = gainF < gainE ? gainF : gainE;
        const m = (fracStore[r * MAXN + c] + fracStore[(H + c) * MAXN + r]) / 2;
        const md = m >= 0.5 ? m - 0.5 : 0.5 - m;
        if (gm > bestGain || (gm === bestGain && md < bestMarg)) { bestGain = gm; bestCell = pos; bestF = gainF; bestE = gainE; bestMarg = md; }
      }
      if (WORK > limit || probed >= 400) break;
    }
    if (forces.length > 0) {
      const seeds = [];
      const seen = new Uint8Array(H + W);
      for (const [pos, v] of forces) {
        g[pos] = v;
        const r = (pos / W) | 0, c = pos % W;
        if (!seen[r]) { seen[r] = 1; seeds.push(r); }
        if (!seen[H + c]) { seen[H + c] = 1; seeds.push(H + c); }
      }
      return { status: "forced", seeds };
    }
    return { status: "stalled", cell: bestCell, gainF: bestF, gainE: bestE };
  }
  function dfs(g, depth, seeds) {
    if (WORK > limit || depth > 1000) return false;
    let pr = propagate(g, seeds, true);
    if (!pr.ok) return false;
    let unk = noteBest(g);
    if (unk === 0) { solved = g.slice(); return true; }
    while (true) {
      if (WORK > limit) return false;
      const pb = probe(g);
      if (pb.status === "contra" || pb.status === "over") return false;
      if (pb.status === "forced") {
        pr = propagate(g, pb.seeds, true);
        if (!pr.ok) return false;
        unk = noteBest(g);
        if (unk === 0) { solved = g.slice(); return true; }
        continue;
      }
      // Stalled: branch on the probe cell only if probing gave real
      // information (some gain on either side); otherwise use combined
      // row+column marginals, cell closest to one half, evidence-first.
      let cell = -1, firstVal = 1;
      if (pb.cell >= 0 && (pb.gainF > 0 || pb.gainE > 0)) {
        cell = pb.cell;
        if (pb.gainF !== pb.gainE) firstVal = pb.gainF > pb.gainE ? 1 : 0;
        else {
          const r = (cell / W) | 0, c = cell % W;
          const m = (fracStore[r * MAXN + c] + fracStore[(H + c) * MAXN + r]) / 2;
          firstVal = m >= 0.5 ? 1 : 0;
        }
      } else {
        let bestM = 2, cellM = -1, valM = 1;
        for (let pos = 0; pos < N; pos++) {
          if (g[pos] !== -1) continue;
          const r = (pos / W) | 0, c = pos % W;
          const m = (fracStore[r * MAXN + c] + fracStore[(H + c) * MAXN + r]) / 2;
          const d = m >= 0.5 ? m - 0.5 : 0.5 - m;
          if (d < bestM) { bestM = d; cellM = pos; valM = m >= 0.5 ? 1 : 0; }
        }
        if (cellM < 0) return false;
        cell = cellM; firstVal = valM;
      }
      STAT_BRANCHES++;
      const br = (cell / W) | 0, bc = cell % W;
      for (let t = 0; t < 2; t++) {
        const v = t === 0 ? firstVal : 1 - firstVal;
        const g2 = g.slice(); g2[cell] = v;
        if (dfs(g2, depth + 1, [br, H + bc])) return true;
        if (WORK > limit) return false;
      }
      return false;
    }
  }

  if (WORK >= WORK_LIMIT) {
    return { grid: best, solved: false, unknown: bestUnknown, work: 0 };
  }
  const grid = new Int8Array(N).fill(-1);
  dfs(grid, 0, allSeeds);
  let out = solved;
  if (out && !verifyGrid(p, out)) out = null;
  if (!out) out = best;
  // Unknown cells in best-effort grid become empty.
  const finalGrid = new Int8Array(N);
  for (let i = 0; i < N; i++) finalGrid[i] = out[i] === 1 ? 1 : 0;
  return { grid: finalGrid, solved: !!solved && !!out && solved === out, unknown: bestUnknown, work: WORK - startWork };
}

function main() {
  const ids = fs.readdirSync(INPUT_DIR).sort().filter((d) => {
    try { return fs.statSync(path.join(INPUT_DIR, d)).isDirectory(); } catch { return false; }
  });
  const puzzles = ids.map((id) => ({ id, ...parsePuzzle(path.join(INPUT_DIR, id)) }));
  // Solve smallest first; each puzzle may use up to 90% of the budget that
  // remains, so cheap puzzles leave almost everything to the harder ones
  // behind them while a hard puzzle cannot starve everything after it.
  const order = [...puzzles].sort((a, b) => (a.W * a.H - b.W * b.H) || (a.id < b.id ? -1 : 1));
  let score = 0;
  for (const p of order) {
    const cap = Math.floor((WORK_LIMIT - WORK) * 0.9);
    const res = solveOne(p, cap);
    const ok = verifyGrid(p, res.grid);
    if (ok) score += 100000;
    const outDir = path.join(OUTPUT_DIR, p.id);
    fs.mkdirSync(outDir, { recursive: true });
    const lines = [];
    for (let r = 0; r < p.H; r++) {
      let s = "";
      for (let c = 0; c < p.W; c++) s += res.grid[r * p.W + c] === 1 ? "#" : ".";
      lines.push(s);
    }
    fs.writeFileSync(path.join(outDir, "solution.txt"), lines.join("\n") + "\n");
    console.log(p.id, p.W + "x" + p.H, ok ? "SOLVED" : "unsolved unk=" + res.unknown, "work=" + res.work);
  }
  console.log("SCORE=" + score + " TOTAL_WORK=" + WORK + " BRANCHES=" + STAT_BRANCHES + " PROBES=" + STAT_PROBES);
}

const isMain = process.argv[1] ? path.resolve(process.argv[1]) === new URL(import.meta.url).pathname : false;
if (isMain) main();
