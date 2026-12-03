// Nonogram solver v2: propagation + belief propagation + decimation,
// then pair-flip local search on the remaining core, with an exact
// finish that isolates the violated lines.
//
// One program answers a whole set: it reads /input/<id>/puzzle.txt for
// every instance and writes /output/<id>/solution.txt, '#' filled and '.'
// empty. The search is budgeted by counted work, never by the clock, so
// two runs on one set write the same bytes.
//
// Why this shape: line solving alone fixes almost nothing on these
// puzzles (a 44-cell row with eleven blocks and slack fourteen has
// millions of placements). Belief propagation over the board's factor
// graph, with agreement decimation, fixes most cells correctly and
// leaves a core of a few hundred. Exact backtracking stalls on that
// core, and single-flip local search stalls in shallow minima (cost
// 4-10) it cannot leave one flip at a time. Two flips at once can fix
// two lines together, which is what escapes those minima; and when the
// local search has pushed the cost low, the few violated lines can be
// cut out and finished exactly.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budget. One unit is roughly one DP cell of one line solve. The run
// is counted, never clocked, so the output is deterministic.
const TOTAL_WORK = 2_000_000_000;

const budget = { used: 0, limit: TOTAL_WORK };
function work(n) {
  budget.used += n;
  return budget.used <= budget.limit;
}

// Deterministic PRNG (xorshift32). One stream per puzzle, seeded from a
// fixed constant plus the puzzle index. No clock, no Math.random.
function makeRng(seed) {
  let s = (seed ^ 0x9e3779b9) >>> 0;
  if (s === 0) s = 0x1234567;
  return {
    next() {
      s ^= s << 13;
      s ^= s >>> 17;
      s ^= s << 5;
      return s >>> 0;
    },
    below(n) {
      return this.next() % n;
    },
  };
}

const NEG = -Infinity;
function lse2(a, b) {
  if (a === NEG) return b;
  if (b === NEG) return a;
  if (a - b > 30) return a;
  if (b - a > 30) return b;
  const m = a > b ? a : b;
  return m + Math.log1p(Math.exp(a - m) + Math.exp(b - m) - 1);
}

// ---------------------------------------------------------------------------
// Puzzle input.
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]));
  return { w, h, rows, cols };
}

// ---------------------------------------------------------------------------
// Exact line solving. known: Int8Array of -1 (unknown), 0 (empty), 1
// (filled). forced is filled in with -1/0/1. Returns false when no
// placement of the clue fits the known cells. Placement counts are capped
// at 2: only "none / one / more than one" matters for what is forced.
let sA = new Int32Array(0);
let sB = new Int32Array(0);
let sCap = 0;
function lineSolve(known, clue, n, forced) {
  const k = clue.length;
  const kk = k + 1;
  const need = (n + 1) * kk;
  if (need > sCap) {
    sCap = need;
    sA = new Int32Array(need);
    sB = new Int32Array(need);
  }
  const A = sA;
  const B = sB;
  A.fill(0, 0, need);
  B.fill(0, 0, need);
  const fillPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) fillPref[i + 1] = fillPref[i] + (known[i] !== 0 ? 1 : 0);
  const fillable = (a, b) => fillPref[b + 1] - fillPref[a] === b - a + 1;
  const emptyOk = (i) => known[i] !== 1;

  // A[i][j]: placements of the first j blocks in the first i cells.
  A[0] = 1;
  for (let i = 1; i <= n; i++) {
    const row = i * kk;
    const prev = (i - 1) * kk;
    A[row] = emptyOk(i - 1) ? A[prev] : 0;
    for (let j = 1; j <= k; j++) {
      let v = emptyOk(i - 1) ? A[prev + j] : 0;
      const L = clue[j - 1];
      if (i >= L) {
        const s = i - L;
        if (fillable(s, i - 1)) {
          if (s === 0) {
            if (j === 1) v += 1;
          } else if (emptyOk(s - 1)) {
            v += A[(s - 1) * kk + (j - 1)];
          }
        }
      }
      A[row + j] = v > 2 ? 2 : v;
    }
  }
  if (A[n * kk + k] === 0) return false;

  // B[i][j]: placements of blocks j..k-1 in cells i..n-1.
  B[n * kk + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const row = i * kk;
    const next = (i + 1) * kk;
    B[row + k] = emptyOk(i) ? B[next + k] : 0;
    for (let j = k - 1; j >= 0; j--) {
      let v = emptyOk(i) ? B[next + j] : 0;
      const L = clue[j];
      if (i + L <= n && fillable(i, i + L - 1)) {
        const after = i + L;
        if (after === n) {
          if (j === k - 1) v += 1;
        } else if (emptyOk(after)) {
          v += B[(after + 1) * kk + (j + 1)];
        }
      }
      B[row + j] = v > 2 ? 2 : v;
    }
  }

  const canEmpty = new Uint8Array(n);
  for (let p = 0; p < n; p++) {
    if (!emptyOk(p)) continue;
    for (let j = 0; j <= k; j++) {
      if (A[p * kk + j] > 0 && B[(p + 1) * kk + j] > 0) {
        canEmpty[p] = 1;
        break;
      }
    }
  }
  const canFill = new Uint8Array(n);
  for (let j = 0; j < k; j++) {
    const L = clue[j];
    for (let s = 0; s + L <= n; s++) {
      if (!fillable(s, s + L - 1)) continue;
      if (s > 0 && !emptyOk(s - 1)) continue;
      const prefix = s === 0 ? (j === 0 ? 1 : 0) : A[(s - 1) * kk + j];
      if (prefix === 0) continue;
      const after = s + L;
      let suffix;
      if (after === n) suffix = j + 1 === k ? 1 : 0;
      else if (emptyOk(after)) suffix = B[(after + 1) * kk + (j + 1)];
      else continue;
      if (suffix === 0) continue;
      for (let p = s; p < s + L; p++) canFill[p] = 1;
    }
  }
  for (let p = 0; p < n; p++) {
    if (canFill[p] && !canEmpty[p]) forced[p] = 1;
    else if (canEmpty[p] && !canFill[p]) forced[p] = 0;
    else if (canFill[p] && canEmpty[p]) forced[p] = -1;
    else return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Min-plus line tables. vals: Int8Array of 0/1, the line's current values.
// dist is the fewest flips that make the line satisfy its clue. distEmpty[p]
// is the cheapest total cost of a placement with cell p empty, distFill[p]
// the same with p filled (both include p's own cost). Flipping p then costs
// min(distEmpty[p] - e[p] + f[p], distFill[p] - f[p] + e[p]) where e/f are
// p's empty/filled costs before the flip.
const INF = 1e9;
let tF = new Int32Array(0);
let tB = new Int32Array(0);
let tCap = 0;
function lineTables(clue, vals, n) {
  const k = clue.length;
  const kk = k + 1;
  const need = (n + 1) * kk;
  if (need > tCap) {
    tCap = need;
    tF = new Int32Array(need);
    tB = new Int32Array(need);
  }
  const F = tF;
  const B = tB;
  const e = new Int32Array(n);
  const f = new Int32Array(n);
  const prefF = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    e[i] = vals[i] === 0 ? 0 : 1;
    f[i] = vals[i] === 1 ? 0 : 1;
    prefF[i + 1] = prefF[i] + f[i];
  }
  for (let i = 0; i < need; i++) {
    F[i] = INF;
    B[i] = INF;
  }
  // F[i][j]: cheapest cost of the first j blocks in the first i cells.
  F[0] = 0;
  for (let i = 1; i <= n; i++) {
    const row = i * kk;
    const prev = (i - 1) * kk;
    F[row] = F[prev] + e[i - 1];
    for (let j = 1; j <= k; j++) {
      let v = F[prev + j] + e[i - 1];
      const L = clue[j - 1];
      if (i >= L) {
        const s = i - L;
        let pre;
        if (s === 0) pre = j === 1 ? 0 : INF;
        else {
          const a = F[(s - 1) * kk + (j - 1)];
          pre = a >= INF ? INF : a + e[s - 1];
        }
        if (pre < INF) {
          const c = pre + (prefF[i] - prefF[s]);
          if (c < v) v = c;
        }
      }
      F[row + j] = v;
    }
  }
  // B[i][j]: cheapest cost of blocks j..k-1 in cells i..n-1.
  B[n * kk + k] = 0;
  for (let i = n - 1; i >= 0; i--) {
    const row = i * kk;
    const next = (i + 1) * kk;
    B[row + k] = B[next + k] + e[i];
    for (let j = k - 1; j >= 0; j--) {
      let v = B[next + j] + e[i];
      const L = clue[j];
      if (i + L <= n) {
        const after = i + L;
        let suf;
        if (after === n) suf = j === k - 1 ? 0 : INF;
        else {
          const b = B[(after + 1) * kk + (j + 1)];
          suf = b >= INF ? INF : b + e[after];
        }
        if (suf < INF) {
          const c = (prefF[after] - prefF[i]) + suf;
          if (c < v) v = c;
        }
      }
      B[row + j] = v;
    }
  }
  const dist = F[n * kk + k];
  const distEmpty = new Int32Array(n);
  const distFill = new Int32Array(n);
  for (let p = 0; p < n; p++) {
    let bestE = INF;
    for (let j = 0; j <= k; j++) {
      const a = F[p * kk + j];
      const b = B[(p + 1) * kk + j];
      if (a < INF && b < INF) {
        const c = a + b;
        if (c < bestE) bestE = c;
      }
    }
    distEmpty[p] = bestE >= INF ? INF : bestE + e[p];
    let bestF = INF;
    for (let j = 0; j < k; j++) {
      const L = clue[j];
      for (let s = p - L + 1; s <= p; s++) {
        if (s < 0 || s + L > n) continue;
        let pre;
        if (s === 0) pre = j === 0 ? 0 : INF;
        else {
          const a = F[(s - 1) * kk + j];
          pre = a >= INF ? INF : a + e[s - 1];
        }
        if (pre >= INF) continue;
        const after = s + L;
        let suf;
        if (after === n) suf = j + 1 === k ? 0 : INF;
        else {
          const b = B[(after + 1) * kk + (j + 1)];
          suf = b >= INF ? INF : b + e[after];
        }
        if (suf >= INF) continue;
        const c = pre + (prefF[after] - prefF[s]) + suf;
        if (c < bestF) bestF = c;
      }
    }
    distFill[p] = bestF;
  }
  return { dist, distEmpty, distFill, e, f };
}

// ---------------------------------------------------------------------------
// Weighted line DP (log space). w0/w1: per-cell log weights from the other
// factor (0 for a neutral cell, -Infinity for a forbidden value).
// out0/out1: the line's message to each cell, log P(cell empty / filled)
// under the other cells' weights, each pair normalized to sum to 1.
// Returns false when no placement has positive weight.
let wF = new Float64Array(0);
let wB = new Float64Array(0);
let wCap = 0;
function lineMessages(clue, n, w0, w1, out0, out1) {
  const k = clue.length;
  const kk = k + 1;
  const need = (n + 1) * kk;
  if (need > wCap) {
    wCap = need;
    wF = new Float64Array(need);
    wB = new Float64Array(need);
  }
  const F = wF;
  const B = wB;
  F.fill(NEG, 0, need);
  B.fill(NEG, 0, need);
  const pref = new Float64Array(n + 1);
  const prefBad = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    pref[i + 1] = pref[i] + (w1[i] === NEG ? 0 : w1[i]);
    prefBad[i + 1] = prefBad[i] + (w1[i] === NEG ? 1 : 0);
  }
  const blockW = (a, b) => (prefBad[b + 1] - prefBad[a] > 0 ? NEG : pref[b + 1] - pref[a]);

  // F[i][j]: log weight of placing the first j blocks in the first i cells.
  F[0] = 0;
  for (let i = 1; i <= n; i++) {
    const row = i * kk;
    const prev = (i - 1) * kk;
    F[row] = F[prev] === NEG || w0[i - 1] === NEG ? NEG : F[prev] + w0[i - 1];
    for (let j = 1; j <= k; j++) {
      let v = F[prev + j] === NEG || w0[i - 1] === NEG ? NEG : F[prev + j] + w0[i - 1];
      const L = clue[j - 1];
      if (i >= L) {
        const s = i - L;
        const bw = blockW(s, i - 1);
        if (bw !== NEG) {
          let prefix;
          if (s === 0) prefix = j === 1 ? 0 : NEG;
          else prefix = F[(s - 1) * kk + (j - 1)] === NEG || w0[s - 1] === NEG
            ? NEG
            : F[(s - 1) * kk + (j - 1)] + w0[s - 1];
          if (prefix !== NEG) v = lse2(v, prefix + bw);
        }
      }
      F[row + j] = v;
    }
  }
  if (F[n * kk + k] === NEG) return false;

  // B[i][j]: log weight of placing blocks j..k-1 in cells i..n-1.
  B[n * kk + k] = 0;
  for (let i = n - 1; i >= 0; i--) {
    const row = i * kk;
    const next = (i + 1) * kk;
    B[row + k] = B[next + k] === NEG || w0[i] === NEG ? NEG : B[next + k] + w0[i];
    for (let j = k - 1; j >= 0; j--) {
      let v = B[next + j] === NEG || w0[i] === NEG ? NEG : B[next + j] + w0[i];
      const L = clue[j];
      if (i + L <= n) {
        const bw = blockW(i, i + L - 1);
        if (bw !== NEG) {
          const after = i + L;
          let suffix;
          if (after === n) suffix = j === k - 1 ? 0 : NEG;
          else suffix = B[(after + 1) * kk + (j + 1)] === NEG || w0[after] === NEG
            ? NEG
            : B[(after + 1) * kk + (j + 1)] + w0[after];
          if (suffix !== NEG) v = lse2(v, bw + suffix);
        }
      }
      B[row + j] = v;
    }
  }

  const fillAcc = new Float64Array(n).fill(NEG);
  for (let j = 0; j < k; j++) {
    const L = clue[j];
    for (let s = 0; s + L <= n; s++) {
      if (prefBad[s + L] - prefBad[s] > 0) continue;
      const bw = pref[s + L] - pref[s];
      let prefix;
      if (s === 0) prefix = j === 0 ? 0 : NEG;
      else prefix = F[(s - 1) * kk + j] === NEG || w0[s - 1] === NEG
        ? NEG
        : F[(s - 1) * kk + j] + w0[s - 1];
      if (prefix === NEG) continue;
      const after = s + L;
      let suffix;
      if (after === n) suffix = j + 1 === k ? 0 : NEG;
      else suffix = B[(after + 1) * kk + (j + 1)] === NEG || w0[after] === NEG
        ? NEG
        : B[(after + 1) * kk + (j + 1)] + w0[after];
      if (suffix === NEG) continue;
      const base = prefix + bw + suffix;
      for (let q = s; q < s + L; q++) {
        fillAcc[q] = lse2(fillAcc[q], base - w1[q]);
      }
    }
  }
  for (let p = 0; p < n; p++) {
    let e = NEG;
    for (let j = 0; j <= k; j++) {
      const a = F[p * kk + j];
      const b = B[(p + 1) * kk + j];
      if (a !== NEG && b !== NEG) e = lse2(e, a + b);
    }
    const f = fillAcc[p];
    if (e === NEG && f === NEG) return false;
    const m = lse2(e, f);
    out0[p] = e - m;
    out1[p] = f - m;
  }
  return true;
}

// ---------------------------------------------------------------------------
// One puzzle, with belief-propagation state.
class Puzzle {
  constructor(p) {
    this.w = p.w;
    this.h = p.h;
    this.rows = p.rows;
    this.cols = p.cols;
    this.grid = new Int8Array(p.w * p.h).fill(-1);
    this.fixed = new Uint8Array(p.w * p.h); // set by propagation/decimation
    this.rowUnknown = new Int32Array(p.h).fill(p.w);
    this.colUnknown = new Int32Array(p.w).fill(p.h);
    this.lineKnown = new Int8Array(Math.max(p.w, p.h));
    this.lineForced = new Int8Array(Math.max(p.w, p.h));
    this.rowQueue = [];
    this.colQueue = [];
    this.inRowQueue = new Uint8Array(p.h);
    this.inColQueue = new Uint8Array(p.w);
    const n = p.w * p.h;
    this.msgR0 = new Float64Array(n).fill(-Math.log(2));
    this.msgR1 = new Float64Array(n).fill(-Math.log(2));
    this.msgC0 = new Float64Array(n).fill(-Math.log(2));
    this.msgC1 = new Float64Array(n).fill(-Math.log(2));
    const m = Math.max(p.w, p.h);
    this.w0 = new Float64Array(m);
    this.w1 = new Float64Array(m);
    this.o0 = new Float64Array(m);
    this.o1 = new Float64Array(m);
  }

  set(y, x, v, fix) {
    const i = y * this.w + x;
    if (this.grid[i] !== -1) return false;
    this.grid[i] = v;
    if (fix) this.fixed[i] = 1;
    this.rowUnknown[y]--;
    this.colUnknown[x]--;
    return true;
  }

  enqueueRow(y) {
    if (!this.inRowQueue[y]) {
      this.inRowQueue[y] = 1;
      this.rowQueue.push(y);
    }
  }

  enqueueCol(x) {
    if (!this.inColQueue[x]) {
      this.inColQueue[x] = 1;
      this.colQueue.push(x);
    }
  }

  solveLine(isRow, idx) {
    const n = isRow ? this.w : this.h;
    const clue = isRow ? this.rows[idx] : this.cols[idx];
    for (let p = 0; p < n; p++) {
      this.lineKnown[p] = isRow
        ? this.grid[idx * this.w + p]
        : this.grid[p * this.w + idx];
    }
    if (!work((n + 1) * (clue.length + 1) * 2 + n * (clue.length + 1))) {
      return 'budget';
    }
    if (!lineSolve(this.lineKnown, clue, n, this.lineForced)) return 'bad';
    let changed = false;
    for (let p = 0; p < n; p++) {
      const f = this.lineForced[p];
      if (f === -1) continue;
      if (isRow) {
        if (this.grid[idx * this.w + p] === -1) {
          this.set(idx, p, f, true);
          this.enqueueCol(p);
          changed = true;
        }
      } else if (this.grid[p * this.w + idx] === -1) {
        this.set(p, idx, f, true);
        this.enqueueRow(p);
        changed = true;
      }
    }
    return changed ? 'changed' : 'same';
  }

  propagate(seedRows, seedCols) {
    this.rowQueue.length = 0;
    this.colQueue.length = 0;
    this.inRowQueue.fill(0);
    this.inColQueue.fill(0);
    for (const y of seedRows) this.enqueueRow(y);
    for (const x of seedCols) this.enqueueCol(x);
    while (this.rowQueue.length > 0 || this.colQueue.length > 0) {
      while (this.rowQueue.length > 0) {
        const y = this.rowQueue.pop();
        this.inRowQueue[y] = 0;
        const r = this.solveLine(true, y);
        if (r === 'bad') return 'bad';
        if (r === 'budget') return 'budget';
      }
      while (this.colQueue.length > 0) {
        const x = this.colQueue.pop();
        this.inColQueue[x] = 0;
        const r = this.solveLine(false, x);
        if (r === 'bad') return 'bad';
        if (r === 'budget') return 'budget';
      }
    }
    return this.unknownTotal() === 0 ? 'solved' : 'stuck';
  }

  unknownTotal() {
    let t = 0;
    for (let y = 0; y < this.h; y++) t += this.rowUnknown[y];
    return t;
  }

  mostConstrainedLine() {
    let best = null;
    let bestN = Infinity;
    for (let y = 0; y < this.h; y++) {
      const u = this.rowUnknown[y];
      if (u > 0 && u < bestN) {
        bestN = u;
        best = { isRow: true, idx: y, n: u };
      }
    }
    for (let x = 0; x < this.w; x++) {
      const u = this.colUnknown[x];
      if (u > 0 && u < bestN) {
        bestN = u;
        best = { isRow: false, idx: x, n: u };
      }
    }
    return best;
  }

  lineUnknownCells(line) {
    const out = [];
    if (line.isRow) {
      for (let x = 0; x < this.w; x++) {
        if (this.grid[line.idx * this.w + x] === -1) out.push([line.idx, x]);
      }
    } else {
      for (let y = 0; y < this.h; y++) {
        if (this.grid[y * this.w + line.idx] === -1) out.push([y, line.idx]);
      }
    }
    return out;
  }

  clone(withMessages = true) {
    const q = new Puzzle({ w: this.w, h: this.h, rows: this.rows, cols: this.cols });
    q.grid.set(this.grid);
    q.fixed.set(this.fixed);
    q.rowUnknown.set(this.rowUnknown);
    q.colUnknown.set(this.colUnknown);
    if (withMessages) {
      q.msgR0.set(this.msgR0);
      q.msgR1.set(this.msgR1);
      q.msgC0.set(this.msgC0);
      q.msgC1.set(this.msgC1);
    }
    return q;
  }

  snapshot() {
    return {
      grid: this.grid.slice(),
      fixed: this.fixed.slice(),
      rowUnknown: this.rowUnknown.slice(),
      colUnknown: this.colUnknown.slice(),
      msgR0: this.msgR0.slice(),
      msgR1: this.msgR1.slice(),
      msgC0: this.msgC0.slice(),
      msgC1: this.msgC1.slice(),
    };
  }

  restore(s) {
    this.grid.set(s.grid);
    this.fixed.set(s.fixed);
    this.rowUnknown.set(s.rowUnknown);
    this.colUnknown.set(s.colUnknown);
    this.msgR0.set(s.msgR0);
    this.msgR1.set(s.msgR1);
    this.msgC0.set(s.msgC0);
    this.msgC1.set(s.msgC1);
  }
}

// One BP sweep: refresh every row message from the column messages, then
// every column message from the row messages, damped. Returns 'ok', 'bad'
// (a line has no placement left) or 'budget'.
const DAMP = 0.6;
function bpSweep(puz) {
  let maxChange = 0;
  const { w, h } = puz;
  for (let y = 0; y < h; y++) {
    const base = y * w;
    for (let x = 0; x < w; x++) {
      const g = puz.grid[base + x];
      if (g === 1) {
        puz.w0[x] = NEG;
        puz.w1[x] = 0;
      } else if (g === 0) {
        puz.w0[x] = 0;
        puz.w1[x] = NEG;
      } else {
        puz.w0[x] = puz.msgC0[base + x];
        puz.w1[x] = puz.msgC1[base + x];
      }
    }
    if (!work((w + 1) * (puz.rows[y].length + 1) * 3)) return { status: 'budget', maxChange };
    if (!lineMessages(puz.rows[y], w, puz.w0, puz.w1, puz.o0, puz.o1)) {
      return { status: 'bad', maxChange };
    }
    for (let x = 0; x < w; x++) {
      if (puz.grid[base + x] !== -1) continue;
      const n0 = DAMP * puz.o0[x] + (1 - DAMP) * puz.msgR0[base + x];
      const n1 = DAMP * puz.o1[x] + (1 - DAMP) * puz.msgR1[base + x];
      const m = lse2(n0, n1);
      const c = Math.max(Math.abs(n0 - m - puz.msgR0[base + x]), Math.abs(n1 - m - puz.msgR1[base + x]));
      if (c > maxChange) maxChange = c;
      puz.msgR0[base + x] = n0 - m;
      puz.msgR1[base + x] = n1 - m;
    }
  }
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) {
      const g = puz.grid[y * w + x];
      if (g === 1) {
        puz.w0[y] = NEG;
        puz.w1[y] = 0;
      } else if (g === 0) {
        puz.w0[y] = 0;
        puz.w1[y] = NEG;
      } else {
        puz.w0[y] = puz.msgR0[y * w + x];
        puz.w1[y] = puz.msgR1[y * w + x];
      }
    }
    if (!work((h + 1) * (puz.cols[x].length + 1) * 3)) return { status: 'budget', maxChange };
    if (!lineMessages(puz.cols[x], h, puz.w0, puz.w1, puz.o0, puz.o1)) {
      return { status: 'bad', maxChange };
    }
    for (let y = 0; y < h; y++) {
      if (puz.grid[y * w + x] !== -1) continue;
      const i = y * w + x;
      const n0 = DAMP * puz.o0[y] + (1 - DAMP) * puz.msgC0[i];
      const n1 = DAMP * puz.o1[y] + (1 - DAMP) * puz.msgC1[i];
      const m = lse2(n0, n1);
      const c = Math.max(Math.abs(n0 - m - puz.msgC0[i]), Math.abs(n1 - m - puz.msgC1[i]));
      if (c > maxChange) maxChange = c;
      puz.msgC0[i] = n0 - m;
      puz.msgC1[i] = n1 - m;
    }
  }
  return { status: 'ok', maxChange };
}

function bpRun(puz, maxIter) {
  for (let it = 0; it < maxIter; it++) {
    const r = bpSweep(puz);
    if (r.status !== 'ok') return r.status;
    if (r.maxChange < 0.01) return 'ok';
  }
  return 'ok';
}

// Belief P(filled) per unknown cell, from the row and column messages.
function beliefs(puz) {
  const out = new Float64Array(puz.w * puz.h);
  for (let i = 0; i < puz.w * puz.h; i++) {
    if (puz.grid[i] !== -1) {
      out[i] = puz.grid[i];
      continue;
    }
    const l0 = puz.msgR0[i] + puz.msgC0[i];
    const l1 = puz.msgR1[i] + puz.msgC1[i];
    const m = lse2(l0, l1);
    out[i] = Math.exp(l1 - m);
  }
  return out;
}

// Decimate by agreement: fix a cell only when the row factor and the
// column factor agree on its value, each confident on its own. In small
// batches of 16, with a snapshot rollback: loopy BP can be confidently
// wrong on a few cells in its first rounds, and fixing a whole batch of
// those at once poisons the board beyond recovery. A batch whose
// propagation contradicts is rolled back whole and its cells are
// blacklisted for this attempt.
function decimate(puz, agree, maxRounds, bpIters) {
  const { w, h } = puz;
  for (let round = 0; round < maxRounds; round++) {
    // BP runs up to bpIters iterations per round. The reference solver
    // runs 20 every round (its depth is 0 at the top level), and full
    // 20-iteration BP fixes the decimation trajectory on hard boards
    // (it is what cracks the D set). But 20-iteration BP also fixes
    // more cells, and on some boards one of them is wrong, which makes
    // the state unsolvable; the retry attempt uses 8 iterations, a
    // genuinely different (more conservative) decimation trajectory.
    const br = bpRun(puz, bpIters);
    if (br === 'bad' || br === 'budget') return br;
    const cands = [];
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (puz.grid[i] !== -1) continue;
        const dR = puz.msgR1[i] - puz.msgR0[i];
        const dC = puz.msgC1[i] - puz.msgC0[i];
        if (dR === 0 || dC === 0) continue;
        if (Math.sign(dR) !== Math.sign(dC)) continue;
        const agreeNow = Math.min(Math.abs(dR), Math.abs(dC));
        if (agreeNow < agree) continue;
        cands.push([agreeNow, i, dR > 0 ? 1 : 0]);
      }
    }
    if (cands.length === 0) return 'stalled';
    cands.sort((a, b) => b[0] - a[0]);
    // Fix the most-agreed cells first, up to 256 in one batch, then
    // propagate once. Fixing in small batches with propagation between
    // them amplifies a single wrong fix: the intermediate propagation
    // "forces" cells that are only consistent with the wrong fix, and
    // later batches then contradict and stall decimation with a huge
    // core left (on one board 16-cell batches left 1345 unknowns where
    // one 256-cell batch leaves 184). If the batch's propagation
    // contradicts, roll it back and split the batch in half, retrying
    // each half: the half without the wrong cell fixes in one go (as in
    // the large-batch trajectory), and only the wrong cell itself is
    // dropped. A single-cell split that contradicts is skipped.
    const batch = cands.slice(0, 256);
    const fixed = fixBatch(puz, batch, w);
    if (fixed === 'solved') return 'solved';
    if (fixed === 'budget') return 'budget';
    if (fixed === 0) return 'stalled';
  }
  return 'stalled';
}

// Fix a batch of candidate cells (each [agree, index, value]) by setting
// them all and propagating once. On contradiction, roll back and split
// the batch in half, retrying each half; a lone cell that contradicts is
// skipped. Returns the number of batch cells fixed, or 'solved' /
// 'budget' when the propagation reports those.
function fixBatch(puz, cells, w) {
  if (cells.length === 0) return 0;
  if (cells.length === 1) {
    const [, i, v] = cells[0];
    const y = Math.floor(i / w);
    const x = i % w;
    const snap = puz.snapshot();
    if (!puz.set(y, x, v, true)) return 0;
    const r = puz.propagate([y], [x]);
    if (r === 'solved') return 'solved';
    if (r === 'budget') return 'budget';
    if (r === 'bad') {
      puz.restore(snap);
      return 0;
    }
    return 1;
  }
  const snap = puz.snapshot();
  const rows = [];
  const cols = [];
  const seenR = new Set();
  const seenC = new Set();
  let n = 0;
  for (const [, i, v] of cells) {
    const y = Math.floor(i / w);
    const x = i % w;
    if (puz.set(y, x, v, true)) {
      n++;
      if (!seenR.has(y)) {
        seenR.add(y);
        rows.push(y);
      }
      if (!seenC.has(x)) {
        seenC.add(x);
        cols.push(x);
      }
    }
  }
  if (n === 0) return 0;
  const r = puz.propagate(rows, cols);
  if (r === 'solved') return 'solved';
  if (r === 'budget') return 'budget';
  if (r === 'bad') {
    puz.restore(snap);
    const mid = Math.floor(cells.length / 2);
    const left = fixBatch(puz, cells.slice(0, mid), w);
    if (left === 'solved' || left === 'budget') return left;
    const right = fixBatch(puz, cells.slice(mid), w);
    if (right === 'solved' || right === 'budget') return right;
    return left + right;
  }
  return n;
}

// ---------------------------------------------------------------------------
// Pair-flip local search on a decimated core.
//
// Cost is the sum over every row and column of lineTables().dist: the
// fewest flips that would make that line satisfy its clue. Cost 0 is a
// solved grid. A single flip changes two lines (its row and its column),
// and each line's new distance is O(1) from its tables, so a single-flip
// delta is O(1). A pair of flips in different rows and different columns
// touches four distinct lines, so its delta is the sum of the two single
// deltas. A pair inside one row needs one fresh line DP for that row.
// Single flips walk downhill; when none improves, pair flips are what
// escape a shallow minimum (a cost 4-10 state is a few lines each off by
// one or two flips, and one pair can fix two of them at once).
class LocalSearch {
  constructor(puz, belief, rng) {
    this.w = puz.w;
    this.h = puz.h;
    this.rows = puz.rows;
    this.cols = puz.cols;
    this.rng = rng;
    this.vals = new Int8Array(puz.w * puz.h);
    this.fixed = puz.fixed; // cells propagation/decimation set: never flipped
    this.core = [];
    for (let i = 0; i < puz.w * puz.h; i++) {
      if (puz.grid[i] === -1) {
        this.core.push(i);
        this.vals[i] = belief[i] >= 0.5 ? 1 : 0;
      } else {
        this.vals[i] = puz.grid[i];
      }
    }
    this.lineBuf = new Int8Array(Math.max(puz.w, puz.h));
    this.rowT = new Array(puz.h);
    this.colT = new Array(puz.w);
    this.rowDist = new Int32Array(puz.h);
    this.colDist = new Int32Array(puz.w);
    this.cost = 0;
    this.ok = this.rebuildAll();
    this.bestCost = this.cost;
    this.bestVals = this.vals.slice();
    this.exhaustiveCalls = 0;
  }

  rowVals(y) {
    const b = this.lineBuf;
    for (let x = 0; x < this.w; x++) b[x] = this.vals[y * this.w + x];
    return b;
  }

  colVals(x) {
    const b = this.lineBuf;
    for (let y = 0; y < this.h; y++) b[y] = this.vals[y * this.w + x];
    return b;
  }

  rebuildAll() {
    this.cost = 0;
    for (let y = 0; y < this.h; y++) {
      if (!work((this.w + 1) * (this.rows[y].length + 1) * 6)) return false;
      const t = lineTables(this.rows[y], this.rowVals(y), this.w);
      this.rowT[y] = t;
      this.rowDist[y] = t.dist;
      this.cost += t.dist;
    }
    for (let x = 0; x < this.w; x++) {
      if (!work((this.h + 1) * (this.cols[x].length + 1) * 6)) return false;
      const t = lineTables(this.cols[x], this.colVals(x), this.h);
      this.colT[x] = t;
      this.colDist[x] = t.dist;
      this.cost += t.dist;
    }
    return true;
  }

  recomputeRow(y) {
    const t = lineTables(this.rows[y], this.rowVals(y), this.w);
    this.cost += t.dist - this.rowDist[y];
    this.rowT[y] = t;
    this.rowDist[y] = t.dist;
  }

  recomputeCol(x) {
    const t = lineTables(this.cols[x], this.colVals(x), this.h);
    this.cost += t.dist - this.colDist[x];
    this.colT[x] = t;
    this.colDist[x] = t.dist;
  }

  // New distance of a line after flipping its cell p, from its tables.
  flippedDist(t, p) {
    const e = t.e[p];
    const f = t.f[p];
    const a = t.distEmpty[p] - e + f;
    const b = t.distFill[p] - f + e;
    return a < b ? a : b;
  }

  // Delta of flipping cell (y, x), from the row and column tables.
  singleDelta(y, x) {
    const rt = this.rowT[y];
    const ct = this.colT[x];
    if (!rt || !ct) return 1e6; // table missing: never pick this flip
    const rd = this.flippedDist(rt, x) - this.rowDist[y];
    const cd = this.flippedDist(ct, y) - this.colDist[x];
    return rd + cd;
  }

  applySingle(y, x) {
    const i = y * this.w + x;
    this.vals[i] = 1 - this.vals[i];
    if (!work((this.w + 1) * (this.rows[y].length + 1) * 6 + (this.h + 1) * (this.cols[x].length + 1) * 6)) return false;
    this.recomputeRow(y);
    this.recomputeCol(x);
    return true;
  }

  applyPair(a, b) {
    const y1 = Math.floor(a / this.w);
    const x1 = a % this.w;
    const y2 = Math.floor(b / this.w);
    const x2 = b % this.w;
    this.vals[a] = 1 - this.vals[a];
    this.vals[b] = 1 - this.vals[b];
    if (!work(4 * (this.w + this.h) * 6)) return false;
    this.recomputeRow(y1);
    if (y2 !== y1) this.recomputeRow(y2);
    this.recomputeCol(x1);
    if (x2 !== x1) this.recomputeCol(x2);
    return true;
  }

  // Distance of row y if cells x1 and x2 were both flipped (fresh DP).
  rowPairDist(y, x1, x2) {
    const b = this.lineBuf;
    for (let x = 0; x < this.w; x++) b[x] = this.vals[y * this.w + x];
    b[x1] = 1 - b[x1];
    b[x2] = 1 - b[x2];
    if (!work((this.w + 1) * (this.rows[y].length + 1) * 6)) return null;
    return lineTables(this.rows[y], b, this.w).dist;
  }

  colPairDist(x, y1, y2) {
    const b = this.lineBuf;
    for (let y = 0; y < this.h; y++) b[y] = this.vals[y * this.w + x];
    b[y1] = 1 - b[y1];
    b[y2] = 1 - b[y2];
    if (!work((this.h + 1) * (this.cols[x].length + 1) * 6)) return null;
    return lineTables(this.cols[x], b, this.h).dist;
  }

  violatedLines() {
    const rows = [];
    const cols = [];
    for (let y = 0; y < this.h; y++) if (this.rowDist[y] > 0) rows.push(y);
    for (let x = 0; x < this.w; x++) if (this.colDist[x] > 0) cols.push(x);
    return { rows, cols };
  }

  coreCellsInRow(y) {
    const out = [];
    for (let x = 0; x < this.w; x++) {
      const i = y * this.w + x;
      if (!this.fixed[i]) out.push(i);
    }
    return out;
  }

  coreCellsInCol(x) {
    const out = [];
    for (let y = 0; y < this.h; y++) {
      const i = y * this.w + x;
      if (!this.fixed[i]) out.push(i);
    }
    return out;
  }

  // Best single flip (most negative delta) among the core cells of the
  // given lines. Returns [delta, index] or null.
  bestSingleInLines(lines, isRow) {
    let best = null;
    for (const idx of lines) {
      const cells = isRow ? this.coreCellsInRow(idx) : this.coreCellsInCol(idx);
      for (const i of cells) {
        const y = Math.floor(i / this.w);
        const x = i % this.w;
        const d = this.singleDelta(y, x);
        if (best === null || d < best[0]) best = [d, i];
      }
      if (!work(16)) return best;
    }
    return best;
  }

  // Best pair flip. Cross pairs: one cell from a violated row, one from a
  // violated column, in different rows and columns. Same-line pairs: two
  // cells of the most violated row (or column), via a fresh line DP.
  // Returns [delta, a, b] or null.
  bestPair() {
    const { rows, cols } = this.violatedLines();
    if (rows.length === 0 || cols.length === 0) return null;
    // Most violated row and column.
    let R = rows[0];
    for (const y of rows) if (this.rowDist[y] > this.rowDist[R]) R = y;
    let C = cols[0];
    for (const x of cols) if (this.colDist[x] > this.colDist[C]) C = x;

    // Candidate pools: core cells of R and of C, best single-delta first.
    const poolA = this.coreCellsInRow(R).map((i) => {
      const y = Math.floor(i / this.w);
      const x = i % this.w;
      return [this.singleDelta(y, x), i];
    });
    poolA.sort((a, b) => a[0] - b[0]);
    const poolB = this.coreCellsInCol(C).map((i) => {
      const y = Math.floor(i / this.w);
      const x = i % this.w;
      return [this.singleDelta(y, x), i];
    });
    poolB.sort((a, b) => a[0] - b[0]);
    if (!work(32)) return null;
    // Small pools: evaluate every cross pair. Large pools: the ten best
    // single deltas on each side.
    const topA = poolA.length * poolB.length <= 400 ? poolA : poolA.slice(0, 10);
    const topB = poolA.length * poolB.length <= 400 ? poolB : poolB.slice(0, 10);
    let best = null;
    for (const [da, a] of topA) {
      const y1 = Math.floor(a / this.w);
      const x1 = a % this.w;
      if (x1 === C) continue; // same column as b's: lines would overlap
      for (const [db, b] of topB) {
        const y2 = Math.floor(b / this.w);
        const x2 = b % this.w;
        if (y2 === R) continue; // same row as a's
        if (x2 === x1 || y2 === y1) continue;
        const d = da + db;
        if (best === null || d < best[0]) best = [d, a, b];
      }
    }
    // Same-row pairs inside R: only when the row is off by at least two
    // (a pair inside a row off by one cannot be the fix), best cells first.
    const topRow = this.rowDist[R] >= 2 ? topA.slice(0, 4) : [];
    for (let p = 0; p < topRow.length; p++) {
      for (let q = p + 1; q < topRow.length; q++) {
        const a = topRow[p][1];
        const b = topRow[q][1];
        const x1 = a % this.w;
        const x2 = b % this.w;
        const nd = this.rowPairDist(R, x1, x2);
        if (nd === null) return best;
        const y1 = Math.floor(a / this.w);
        const d = (nd - this.rowDist[R])
          + (this.flippedDist(this.colT[x1], y1) - this.colDist[x1])
          + (this.flippedDist(this.colT[x2], y1) - this.colDist[x2]);
        if (best === null || d < best[0]) best = [d, a, b];
      }
    }
    // Same-column pairs inside C.
    const topCol = this.colDist[C] >= 2 ? topB.slice(0, 4) : [];
    for (let p = 0; p < topCol.length; p++) {
      for (let q = p + 1; q < topCol.length; q++) {
        const a = topCol[p][1];
        const b = topCol[q][1];
        const y1 = Math.floor(a / this.w);
        const y2 = Math.floor(b / this.w);
        const nd = this.colPairDist(C, y1, y2);
        if (nd === null) return best;
        const x1 = a % this.w;
        const d = (nd - this.colDist[C])
          + (this.flippedDist(this.rowT[y1], x1) - this.rowDist[y1])
          + (this.flippedDist(this.rowT[y2], x1) - this.rowDist[y2]);
        if (best === null || d < best[0]) best = [d, a, b];
      }
    }
    return best;
  }

  // Rebuild all tables without charging work: used only to restore the
  // best state seen (whose flips were already charged when applied).
  rebuildAllFree() {
    this.cost = 0;
    for (let y = 0; y < this.h; y++) {
      const t = lineTables(this.rows[y], this.rowVals(y), this.w);
      this.rowT[y] = t;
      this.rowDist[y] = t.dist;
      this.cost += t.dist;
    }
    for (let x = 0; x < this.w; x++) {
      const t = lineTables(this.cols[x], this.colVals(x), this.h);
      this.colT[x] = t;
      this.colDist[x] = t.dist;
      this.cost += t.dist;
    }
    return true;
  }

  // Put the search back on the best state it ever reached, with tables
  // consistent with it. Callers (the hybrid finish) need the state that
  // goes with bestCost, not whatever the last perturbation left behind.
  restoreBest() {
    this.vals.set(this.bestVals);
    this.rebuildAllFree();
    this.cost = this.trueCost();
  }

  // Recompute the cost from scratch (guards against incremental drift).
  trueCost() {
    let c = 0;
    for (let y = 0; y < this.h; y++) c += this.rowDist[y];
    for (let x = 0; x < this.w; x++) c += this.colDist[x];
    return c;
  }

  // Exhaustive pair search over the whole core. Only worth it at low
  // cost: the solution is usually a couple of flips from the best state,
  // but the two cells need not sit in the most violated row or column,
  // which is all the cheap pool looks at. Cross pairs (different rows and
  // columns) are O(1) each from the single deltas; same-line pairs need a
  // fresh line DP and are limited to violated lines' best cells.
  // Returns [delta, a, b] or null.
  exhaustivePairs() {
    let best = null;
    const core = this.core;
    for (let p = 0; p < core.length; p++) {
      const a = core[p];
      const y1 = Math.floor(a / this.w);
      const x1 = a % this.w;
      const da = this.singleDelta(y1, x1);
      if (da > 4) continue; // a flip this bad cannot be half of a good pair
      for (let q = p + 1; q < core.length; q++) {
        const b = core[q];
        const y2 = Math.floor(b / this.w);
        const x2 = b % this.w;
        if (y2 === y1 || x2 === x1) continue;
        const d = da + this.singleDelta(y2, x2);
        if (best === null || d < best[0]) best = [d, a, b];
      }
      if (!work(64)) return best;
    }
    // Same-row pairs inside violated rows, best cells first.
    const { rows, cols } = this.violatedLines();
    for (const y of rows) {
      const cells = this.coreCellsInRow(y)
        .map((i) => [this.singleDelta(y, i % this.w), i])
        .sort((u, v) => u[0] - v[0])
        .slice(0, 8);
      for (let p = 0; p < cells.length; p++) {
        for (let q = p + 1; q < cells.length; q++) {
          const a = cells[p][1];
          const b = cells[q][1];
          const x1 = a % this.w;
          const x2 = b % this.w;
          const nd = this.rowPairDist(y, x1, x2);
          if (nd === null) return best;
          const d = (nd - this.rowDist[y])
            + (this.flippedDist(this.colT[x1], y) - this.colDist[x1])
            + (this.flippedDist(this.colT[x2], y) - this.colDist[x2]);
          if (best === null || d < best[0]) best = [d, a, b];
        }
      }
    }
    for (const x of cols) {
      const cells = this.coreCellsInCol(x)
        .map((i) => [this.singleDelta(Math.floor(i / this.w), x), i])
        .sort((u, v) => u[0] - v[0])
        .slice(0, 8);
      for (let p = 0; p < cells.length; p++) {
        for (let q = p + 1; q < cells.length; q++) {
          const a = cells[p][1];
          const b = cells[q][1];
          const y1 = Math.floor(a / this.w);
          const y2 = Math.floor(b / this.w);
          const nd = this.colPairDist(x, y1, y2);
          if (nd === null) return best;
          const d = (nd - this.colDist[x])
            + (this.flippedDist(this.rowT[y1], x) - this.rowDist[y1])
            + (this.flippedDist(this.rowT[y2], x) - this.rowDist[y2]);
          if (best === null || d < best[0]) best = [d, a, b];
        }
      }
    }
    return best;
  }

  // One restart's worth of search. Returns the solved grid or null.
  runInner() {
    if (!this.ok) return null;
    if (this.cost === 0) return this.vals.slice();
    let stall = 0;
    let perturbations = 0;
    let restarts = 0;
    let sideways = 0;
    this.exhaustiveCalls = 0;
    for (;;) {
      if (this.cost === 0) return this.vals.slice();
      if (budget.used >= budget.limit) return null;
      this.cost = this.trueCost();
      // Most violated line, row or column: a grid can satisfy every row
      // while violating a column (and vice versa), so either side may be
      // the only violated one.
      const { rows, cols } = this.violatedLines();
      if (rows.length === 0 && cols.length === 0) return this.vals.slice();
      let lineIsRow = true;
      let lineIdx = -1;
      if (rows.length > 0) {
        let R = rows[0];
        for (const y of rows) if (this.rowDist[y] > this.rowDist[R]) R = y;
        lineIsRow = true;
        lineIdx = R;
      } else {
        let C = cols[0];
        for (const x of cols) if (this.colDist[x] > this.colDist[C]) C = x;
        lineIsRow = false;
        lineIdx = C;
      }
      const bestSingle = this.bestSingleInLines([lineIdx], lineIsRow);
      if (bestSingle && bestSingle[0] < 0) {
        const i = bestSingle[1];
        if (!this.applySingle(Math.floor(i / this.w), i % this.w)) return null;
        if (this.cost < this.bestCost) {
          this.bestCost = this.cost;
          this.bestVals = this.vals.slice();
          stall = 0;
          perturbations = 0;
        } else {
          stall++;
        }
        continue;
      }
      let bp = this.bestPair();
      if (bp && bp[0] < 0) {
        if (!this.applyPair(bp[1], bp[2])) return null;
        if (this.cost < this.bestCost) {
          this.bestCost = this.cost;
          this.bestVals = this.vals.slice();
          stall = 0;
          perturbations = 0;
        } else {
          stall++;
        }
        sideways = 0;
        continue;
      }
      // Low cost and the cheap pool found nothing: search every pair in
      // the core. The way out is often two cells the cheap pool never
      // looks at. Bounded: each call costs real work.
      if (this.cost <= 8 && this.exhaustiveCalls < 25) {
        this.exhaustiveCalls++;
        const ep = this.exhaustivePairs();
        if (ep && (bp === null || ep[0] < bp[0])) bp = ep;
        if (bp && bp[0] < 0) {
          if (!this.applyPair(bp[1], bp[2])) return null;
          if (this.cost < this.bestCost) {
            this.bestCost = this.cost;
            this.bestVals = this.vals.slice();
            stall = 0;
            perturbations = 0;
          } else {
            stall++;
          }
          sideways = 0;
          continue;
        }
      }
      // No improving move: a sideways pair (delta 0) moves to a different
      // state at the same cost, which is often where the way out is. Cap
      // consecutive sideways moves so the search cannot wander forever.
      if (bp && bp[0] === 0 && sideways < 30) {
        sideways++;
        if (!this.applyPair(bp[1], bp[2])) return null;
        stall++;
        continue;
      }
      sideways = 0;
      // Stuck: take the least-bad single flip (a sideways step), and
      // after a while perturb several cells at once.
      stall++;
      if (bestSingle) {
        const i = bestSingle[1];
        if (!this.applySingle(Math.floor(i / this.w), i % this.w)) return null;
      } else {
        const cells = lineIsRow
          ? this.coreCellsInRow(lineIdx)
          : this.coreCellsInCol(lineIdx);
        if (cells.length === 0) return null;
        const i = cells[this.rng.below(cells.length)];
        if (!this.applySingle(Math.floor(i / this.w), i % this.w)) return null;
      }
      if (stall >= 60) {
        stall = 0;
        perturbations++;
        // Flip a handful of random core cells inside violated lines.
        const v = this.violatedLines();
        for (let t = 0; t < 5; t++) {
          let cells = [];
          if (v.rows.length > 0) {
            const y = v.rows[this.rng.below(v.rows.length)];
            cells = this.coreCellsInRow(y);
          } else if (v.cols.length > 0) {
            const x = v.cols[this.rng.below(v.cols.length)];
            cells = this.coreCellsInCol(x);
          } else {
            break;
          }
          if (cells.length === 0) continue;
          const i = cells[this.rng.below(cells.length)];
          if (!this.applySingle(Math.floor(i / this.w), i % this.w)) return null;
        }
        if (this.cost < this.bestCost) {
          this.bestCost = this.cost;
          this.bestVals = this.vals.slice();
        }
      }
      if (perturbations >= 8) {
        perturbations = 0;
        restarts++;
        if (restarts > 3) return null;
        // Fresh start: best values so far plus noise on a slice of the core.
        for (const i of this.core) {
          this.vals[i] = this.bestVals[i];
        }
        for (let t = 0; t < Math.max(4, Math.floor(this.core.length / 20)); t++) {
          const i = this.core[this.rng.below(this.core.length)];
          this.vals[i] = 1 - this.vals[i];
        }
        if (!this.rebuildAll()) return null;
        if (this.cost < this.bestCost) {
          this.bestCost = this.cost;
          this.bestVals = this.vals.slice();
        }
      }
    }
  }

  // Entry point: on failure, leave the search on the best state it ever
  // reached, so callers (the hybrid finish) work from bestCost's state.
  run() {
    const got = this.runInner();
    if (!got) this.restoreBest();
    return got;
  }
}

// ---------------------------------------------------------------------------
// Exact search for a small remainder: propagate, probe the most
// constrained line (a value whose propagation contradicts fixes the cell),
// then branch on one cell. Fully backtracked.
function probe(puz, cells) {
  const fixed = [];
  for (const [y, x] of cells) {
    if (puz.grid[y * puz.w + x] !== -1) continue;
    let badFilled = false;
    let badEmpty = false;
    for (const v of [1, 0]) {
      const trial = puz.clone(false);
      trial.set(y, x, v, true);
      const r = trial.propagate([y], [x]);
      if (r === 'bad') {
        if (v === 1) badFilled = true;
        else badEmpty = true;
      } else if (r === 'budget') {
        return { status: 'budget', fixed };
      }
    }
    if (badFilled && badEmpty) return { status: 'bad', fixed };
    if (badFilled) {
      puz.set(y, x, 0, true);
      fixed.push([y, x]);
    } else if (badEmpty) {
      puz.set(y, x, 1, true);
      fixed.push([y, x]);
    }
  }
  return { status: fixed.length > 0 ? 'fixed' : 'ok', fixed };
}

function dfsExact(puz, depth, order) {
  const allRows = [];
  for (let y = 0; y < puz.h; y++) allRows.push(y);
  const allCols = [];
  for (let x = 0; x < puz.w; x++) allCols.push(x);
  let r = puz.propagate(allRows, allCols);
  if (r === 'solved') return puz;
  if (r === 'bad' || r === 'budget') return null;
  if (depth > 400) return null;
  for (;;) {
    const line = puz.mostConstrainedLine();
    if (!line || line.n > 24) break;
    const cells = puz.lineUnknownCells(line);
    const pr = probe(puz, cells);
    if (pr.status === 'bad' || pr.status === 'budget') return null;
    if (pr.status === 'ok') break;
    const rows = [];
    const cols = [];
    const seenR = new Set();
    const seenC = new Set();
    for (const [y, x] of pr.fixed) {
      if (!seenR.has(y)) {
        seenR.add(y);
        rows.push(y);
      }
      if (!seenC.has(x)) {
        seenC.add(x);
        cols.push(x);
      }
    }
    r = puz.propagate(rows, cols);
    if (r === 'solved') return puz;
    if (r === 'bad' || r === 'budget') return null;
  }
  let by = -1;
  let bx = -1;
  let vals = [1, 0];
  // order entries are [cell index, preferred value]: try the preferred
  // value first. The caller passes the local search's values, which are a
  // coherent near-solution, so the search goes deep on mostly-right
  // choices and only backtracks where they are wrong.
  for (const [i, pref] of order) {
    if (puz.grid[i] === -1) {
      by = Math.floor(i / puz.w);
      bx = i % puz.w;
      vals = [pref, 1 - pref];
      break;
    }
  }
  if (by < 0) {
    const line = puz.mostConstrainedLine();
    if (!line) return puz;
    const cells = puz.lineUnknownCells(line);
    [by, bx] = cells[0];
  }
  for (const v of vals) {
    const trial = puz.clone(false);
    trial.set(by, bx, v, true);
    const got = dfsExact(trial, depth + 1, order);
    if (got) return got;
    if (budget.used > budget.limit) return null;
  }
  return null;
}

// Exact finish in BP belief order, then blind order: the proven path
// for cores the beliefs describe well. Runs first after decimation, so
// boards the exact search can already crack do not lose budget to the
// local search.
function dfsFinish(puz, belief) {
  const trial = puz.clone(false);
  const { w, h } = trial;
  const order = [];
  for (let i = 0; i < w * h; i++) {
    if (trial.grid[i] === -1) {
      const p1 = belief[i];
      order.push([i, p1 >= 0.5 ? 1 : 0, p1 >= 0.5 ? p1 : 1 - p1]);
    }
  }
  order.sort((a, b) => b[2] - a[2]);
  const order2 = order.map(([i, pref]) => [i, pref]);
  const savedLimit = budget.limit;
  budget.limit = budget.used + Math.floor((savedLimit - budget.used) * 0.8);
  let got = dfsExact(trial.clone(false), 0, order2);
  budget.limit = savedLimit;
  if (got) return got.grid;
  if (budget.used >= savedLimit) return null;
  got = dfsExact(trial.clone(false), 0, []);
  return got ? got.grid : null;
}

// Hybrid finish: two exact searches on the decimated core, each with its
// own share of the work left. First the local search's values, in BP
// confidence order (it cracks most cores fast when the local search is
// nearly right). Then the blind order (most constrained line's first
// unknown cell, filled first): the beliefs can be confidently wrong on
// some boards, and the blind search does not share that failure mode.
// On the practice set's i008 the belief order burns its whole share
// while the blind order solves the same core in a small fraction of it.
function exactFinish(puz, belief, ls) {
  const trial = puz.clone(false);
  const { w, h } = trial;
  // Branch order: most confident cells first (by BP belief); preferred
  // value: the local search's value for that cell.
  const order = [];
  for (let i = 0; i < w * h; i++) {
    if (trial.grid[i] === -1) {
      const p1 = belief[i];
      order.push([i, ls.vals[i], p1 >= 0.5 ? p1 : 1 - p1]);
    }
  }
  order.sort((a, b) => b[2] - a[2]);
  const order2 = order.map(([i, pref]) => [i, pref]);
  const savedLimit = budget.limit;
  budget.limit = budget.used + Math.floor((savedLimit - budget.used) * 0.4);
  let got = dfsExact(trial.clone(false), 0, order2);
  budget.limit = savedLimit;
  if (got) return got.grid;
  if (budget.used >= savedLimit) return null;
  got = dfsExact(trial.clone(false), 0, []);
  return got ? got.grid : null;
}

// ---------------------------------------------------------------------------
function solvePuzzle(p, idx) {
  const attempts = [4.6, 6.9];
  let last = null;
  for (let a = 0; a < attempts.length; a++) {
    const attemptStart = budget.used;
    const attemptEnd = budget.used + Math.floor((budget.limit - budget.used) * (a === 0 ? 0.55 : 1));
    const savedLimit = budget.limit;
    const puz = new Puzzle(p);
    const allRows = [];
    for (let y = 0; y < puz.h; y++) allRows.push(y);
    const allCols = [];
    for (let x = 0; x < puz.w; x++) allCols.push(x);
    let r = puz.propagate(allRows, allCols);
    if (r === 'solved') {
      budget.limit = savedLimit;
      return puz.grid;
    }
    if (r === 'bad' || r === 'budget') {
      last = puz.grid;
      budget.limit = savedLimit;
      if (r === 'budget') break;
      continue;
    }
    // Decimation: at most 70% of this attempt's share. A partially
    // decimated board is still a good start for the local search, so a
    // budget stop here does not skip the search below.
    budget.limit = attemptStart + Math.floor((attemptEnd - attemptStart) * 0.7);
    const d = decimate(puz, attempts[a], 40, a === 0 ? 20 : 8);
    budget.limit = attemptEnd;
    last = puz.grid;
    if (d === 'solved') {
      budget.limit = savedLimit;
      return puz.grid;
    }
    if (d === 'bad') {
      // Decimation fixed a wrong cell: the state is contradictory.
      // Skip the search on it and retry with a stricter agreement.
      budget.limit = savedLimit;
      if (budget.used >= savedLimit) break;
      continue;
    }
    // The two attempts specialize. Attempt 0 runs the exact search
    // only (the reference solver's strategy): it cracks the boards the
    // beliefs describe well. Attempt 1 runs the local search plus the
    // hybrid finish only: it cracks the boards where the exact search
    // fails but a near-solution guides the search. Mixing both in one
    // attempt starves whichever runs second: the exact search needs
    // ~92M on one board while the local search plus hybrid needs most
    // of the remainder on another, and one attempt cannot fund both.
    const belief = beliefs(puz);
    if (a === 0) {
      if (budget.used < attemptEnd) {
        budget.limit = attemptEnd;
        const fin = dfsFinish(puz, belief);
        budget.limit = attemptEnd;
        if (fin) {
          budget.limit = savedLimit;
          return fin;
        }
      }
      budget.limit = savedLimit;
      if (budget.used >= savedLimit) break;
      continue;
    }
    // Local search on the core: up to 90% of this attempt's share.
    budget.limit = attemptStart + Math.floor((attemptEnd - attemptStart) * 0.9);
    const ls = new LocalSearch(puz, belief, makeRng(0x51f7 + idx * 101 + a * 7));
    const got = ls.run();
    budget.limit = attemptEnd;
    if (got) {
      budget.limit = savedLimit;
      return got;
    }
    // Hybrid finish when the local search got the cost low.
    if (ls.ok && ls.bestCost <= 20 && budget.used < attemptEnd) {
      const fin = exactFinish(puz, belief, ls);
      if (fin) {
        budget.limit = savedLimit;
        return fin;
      }
    }
    budget.limit = savedLimit;
    if (budget.used >= savedLimit) break;
  }
  // Unsolved within budget: the partial grid, unknowns empty, is still a
  // valid answer in the stated format (worth 0 for this instance).
  return last;
}

function gridText(p, grid) {
  const lines = [];
  for (let y = 0; y < p.h; y++) {
    let s = '';
    for (let x = 0; x < p.w; x++) s += grid[y * p.w + x] === 1 ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
const ids = readdirSync(INPUT).sort();
for (let i = 0; i < ids.length; i++) {
  const id = ids[i];
  const p = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  // This puzzle's share of the work left, so one hard puzzle cannot starve
  // the rest of the set.
  budget.limit =
    Math.floor((TOTAL_WORK - budget.used) / (ids.length - i)) + budget.used;
  const grid = solvePuzzle(p, i);
  budget.limit = TOTAL_WORK;
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(p, grid));
}
