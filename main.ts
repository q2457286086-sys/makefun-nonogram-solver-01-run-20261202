// Nonogram solver: exact line DP propagation + belief propagation with
// decimation and backtracking search.
//
// One program answers a whole set: it reads /input/<id>/puzzle.txt for every
// instance and writes /output/<id>/solution.txt, '#' filled and '.' empty.
// The search is budgeted by counted work, never by the clock, so two runs on
// one set write the same bytes.
//
// Why belief propagation: these puzzles are drawn so that exact line solving
// fixes almost nothing (a 44-cell row with eleven blocks and slack fourteen
// has millions of placements), so propagation alone leaves ~99% of the cells
// unknown. The board is a binary factor graph: each cell is a variable, each
// row and column clue a factor. A line's factor-to-variable messages are the
// exact marginals of that line under the other factor's beliefs, computed by
// a forward-backward DP over the clue (the same shape as the exact line
// solver, in log space with weights). Iterating those messages gives a
// belief per cell; cells both factors agree on with high confidence are
// fixed (decimation), and when nothing is confident the search branches on
// the most confident cell, likelier value first, with full backtracking.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budget. One unit is roughly one DP cell of one line solve. The run
// is counted, never clocked, so the output is deterministic.
const TOTAL_WORK = 1_500_000_000;

const budget = { used: 0, limit: TOTAL_WORK };
function work(n) {
  budget.used += n;
  return budget.used <= budget.limit;
}

const LN2 = Math.log(2);
const NEG = -Infinity;
function lse2(a, b) {
  if (a === NEG) return b;
  if (b === NEG) return a;
  // One term dominates: the other contributes less than 1e-13.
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
// (filled). forced: Int8Array the same length, filled in with -1/0/1.
// Returns false when no placement of the clue fits the known cells.
let scratchA = new Int32Array(0);
let scratchS = new Int32Array(0);
let scratchCap = 0;
function lineSolve(known, clue, n, forced) {
  const k = clue.length;
  const kk = k + 1;
  const need = (n + 1) * kk;
  if (need > scratchCap) {
    scratchCap = need;
    scratchA = new Int32Array(need);
    scratchS = new Int32Array(need);
  }
  const A = scratchA;
  const S = scratchS;
  A.fill(0, 0, need);
  S.fill(0, 0, need);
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

  // S[i][j]: placements of blocks j..k-1 in cells i..n-1.
  S[n * kk + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const row = i * kk;
    const next = (i + 1) * kk;
    S[row + k] = emptyOk(i) ? S[next + k] : 0;
    for (let j = k - 1; j >= 0; j--) {
      let v = emptyOk(i) ? S[next + j] : 0;
      const L = clue[j];
      if (i + L <= n && fillable(i, i + L - 1)) {
        const after = i + L;
        if (after === n) {
          if (j === k - 1) v += 1;
        } else if (emptyOk(after)) {
          v += S[(after + 1) * kk + (j + 1)];
        }
      }
      S[row + j] = v > 2 ? 2 : v;
    }
  }

  const canEmpty = new Uint8Array(n);
  for (let p = 0; p < n; p++) {
    if (!emptyOk(p)) continue;
    for (let j = 0; j <= k; j++) {
      if (A[p * kk + j] > 0 && S[(p + 1) * kk + j] > 0) {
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
      else if (emptyOk(after)) suffix = S[(after + 1) * kk + (j + 1)];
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
// Weighted line DP (log space). w0/w1: per-cell log weights from the other
// factor (log 1 = 0 for a neutral cell, -Infinity for a forbidden value).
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
  // Prefix sums of the filled log weights, for O(1) block weights. -Inf
  // weights are counted separately: a block holding one has weight -Inf,
  // and subtracting two -Inf prefix sums would be NaN.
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

  // Messages, excluding each cell's own incoming weight. Filled messages
  // are accumulated over placements, not per cell: one placement's weight
  // is shared by every cell it covers, minus that cell's own filled weight.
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
    this.rowUnknown = new Int32Array(p.h).fill(p.w);
    this.colUnknown = new Int32Array(p.w).fill(p.h);
    this.lineKnown = new Int8Array(Math.max(p.w, p.h));
    this.lineForced = new Int8Array(Math.max(p.w, p.h));
    this.rowQueue = [];
    this.colQueue = [];
    this.inRowQueue = new Uint8Array(p.h);
    this.inColQueue = new Uint8Array(p.w);
    // BP messages, log probabilities, uniform at the start.
    const n = p.w * p.h;
    this.msgR0 = new Float64Array(n).fill(-LN2);
    this.msgR1 = new Float64Array(n).fill(-LN2);
    this.msgC0 = new Float64Array(n).fill(-LN2);
    this.msgC1 = new Float64Array(n).fill(-LN2);
    // Scratch for line weights and messages.
    const m = Math.max(p.w, p.h);
    this.w0 = new Float64Array(m);
    this.w1 = new Float64Array(m);
    this.o0 = new Float64Array(m);
    this.o1 = new Float64Array(m);
  }

  set(y, x, v) {
    const i = y * this.w + x;
    if (this.grid[i] !== -1) return false;
    this.grid[i] = v;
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
          this.set(idx, p, f);
          this.enqueueCol(p);
          changed = true;
        }
      } else if (this.grid[p * this.w + idx] === -1) {
        this.set(p, idx, f);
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

  // The line with the fewest unknown cells (> 0): the most constrained.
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

  // withMessages false: the exact search never reads BP messages, and
  // skipping four big array copies makes its trial clones far cheaper.
  clone(withMessages = true) {
    const q = new Puzzle({ w: this.w, h: this.h, rows: this.rows, cols: this.cols });
    q.grid.set(this.grid);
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
}

// One BP sweep: refresh every row message from the column messages, then
// every column message from the row messages, damped. Returns 'ok', 'bad'
// (a line has no placement left) or 'budget'.
const DAMP = 0.6;
// Agreement threshold, log-odds: ln(0.99/0.01) ~ 4.6 per factor.
let AGREE = 4.6;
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

// Run sweeps until the messages settle or maxIter runs out.
function bpRun(puz, maxIter) {
  for (let it = 0; it < maxIter; it++) {
    const r = bpSweep(puz);
    if (r.status !== 'ok') return r.status;
    if (r.maxChange < 0.01) return 'ok';
  }
  return 'ok';
}

// Beliefs of the unknown cells: [index, P(filled), confidence]. Confidence
// is max(P, 1 - P).
function beliefs(puz) {
  const out = [];
  const { w, h } = puz;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (puz.grid[i] !== -1) continue;
      const l0 = puz.msgR0[i] + puz.msgC0[i];
      const l1 = puz.msgR1[i] + puz.msgC1[i];
      const m = lse2(l0, l1);
      const p1 = Math.exp(l1 - m);
      out.push([i, p1, p1 >= 0.5 ? p1 : 1 - p1]);
    }
  }
  return out;
}

const CONF = 0.99;
function dfsBP(puz, depth, seedRows, seedCols) {
  let r = puz.propagate(seedRows, seedCols);
  if (r === 'solved') return puz;
  if (r === 'bad' || r === 'budget') return null;
  if (depth > 60) return null;
  // Decimate by agreement: fix a cell only when the row factor and the
  // column factor agree on its value, each with high confidence on its own.
  // A strong belief from one factor alone is not enough: that is how a
  // wrong fix slips in and can never be undone. Agreement is the guard.
  for (;;) {
    const br = bpRun(puz, depth === 0 ? 20 : 8);
    if (br === 'bad' || br === 'budget') return null;
    const rows = [];
    const cols = [];
    const seenR = new Set();
    const seenC = new Set();
    const { w, h } = puz;
    const cands = [];
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (puz.grid[i] !== -1) continue;
        const dR = puz.msgR1[i] - puz.msgR0[i];
        const dC = puz.msgC1[i] - puz.msgC0[i];
        if (dR === 0 || dC === 0) continue;
        if (Math.sign(dR) !== Math.sign(dC)) continue;
        const agree = Math.min(Math.abs(dR), Math.abs(dC));
        if (agree < AGREE) continue;
        cands.push([agree, i, dR > 0 ? 1 : 0]);
      }
    }
    // Fix the most-agreed cells first, at most 256 a round, so one wrong
    // fix cannot poison a huge batch before BP runs again.
    cands.sort((a, b) => b[0] - a[0]);
    let fixed = 0;
    for (const [, i, v] of cands) {
      if (fixed >= 256) break;
      const y = Math.floor(i / w);
      const x = i % w;
      if (puz.set(y, x, v)) {
        fixed++;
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
    if (fixed === 0) break;
    r = puz.propagate(rows, cols);
    if (r === 'solved') return puz;
    if (r === 'bad' || r === 'budget') return null;
  }
  // Decimation stalled: the bulk is fixed, so the remaining core is small
  // and its lines nearly determined. Finish with exact search: propagation
  // is strong again here, probing proves cells, and branching follows the
  // beliefs (most confident cell first, likelier value first), which is
  // what makes the core tractable instead of blind.
  const bs = beliefs(puz);
  bs.sort((a, b) => b[2] - a[2]);
  // Two finishes, each with its own share of the work left: belief order
  // first (it cracks most cores fast), then blind order (the beliefs can
  // be confidently wrong on some boards, and the blind search does not
  // share that failure mode).
  const savedLimit = budget.limit;
  budget.limit = budget.used + Math.floor((savedLimit - budget.used) * 0.4);
  let got = dfsExact(puz.clone(false), depth, bs);
  budget.limit = savedLimit;
  if (got) return got;
  if (budget.used >= savedLimit) return null;
  return dfsExact(puz.clone(false), depth, []);
}

// Exact search for the decimated remainder: propagate, probe the most
// constrained line (a value whose propagation contradicts fixes the cell),
// then branch on one cell, filled first. Fully backtracked.
function probe(puz, cells) {
  const fixed = [];
  for (const [y, x] of cells) {
    if (puz.grid[y * puz.w + x] !== -1) continue;
    let badFilled = false;
    let badEmpty = false;
    for (const v of [1, 0]) {
      const trial = puz.clone(false);
      trial.set(y, x, v);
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
      puz.set(y, x, 0);
      fixed.push([y, x]);
    } else if (badEmpty) {
      puz.set(y, x, 1);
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
  // Branch on the most confident still-unknown cell from the belief
  // order (likelier value first); if the order is spent, fall back to the
  // most constrained line's first unknown cell.
  let by = -1;
  let bx = -1;
  let vals = [1, 0];
  for (const [i, p1] of order) {
    if (puz.grid[i] === -1) {
      by = Math.floor(i / puz.w);
      bx = i % puz.w;
      vals = p1 >= 0.5 ? [1, 0] : [0, 1];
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
    trial.set(by, bx, v);
    const got = dfsExact(trial, depth + 1, order);
    if (got) return got;
    if (budget.used > budget.limit) return null;
  }
  return null;
}

function solvePuzzle(p) {
  // Attempts with progressively stricter decimation: a failed attempt
  // means some decimated cell was wrong, so the retry trusts agreement
  // less far. Deterministic: the same attempts in the same order.
  const attempts = [4.6, 6.9, 9.2];
  let last = null;
  for (let a = 0; a < attempts.length; a++) {
    AGREE = attempts[a];
    const puz = new Puzzle(p);
    const allRows = [];
    for (let y = 0; y < puz.h; y++) allRows.push(y);
    const allCols = [];
    for (let x = 0; x < puz.w; x++) allCols.push(x);
    // The first attempt gets the whole share: starving it to save work for
    // a retry wastes the attempt that usually succeeds. A retry only runs
    // when the failure was a decimation error, not a budget exhaustion.
    const usedBefore = budget.used;
    const got = dfsBP(puz, 0, allRows, allCols);
    if (got) return got.grid;
    last = puz;
    if (budget.used >= budget.limit) break;
    if (a === attempts.length - 1) break;
    void usedBefore;
  }
  // Unsolved within budget: the partial grid, unknowns empty, is still a
  // valid answer in the stated format (worth 0 for this instance).
  return last.grid;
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
  const grid = solvePuzzle(p);
  budget.limit = TOTAL_WORK;
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(p, grid));
}
