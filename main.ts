// A nonogram solver, written for one job: ten puzzles, one minute.
//
// The shape of it: every line gets solved exactly. A little dynamic program
// walks a line's clue blocks and works out which cells every possible
// placement agrees on, and those cells get filled in everywhere at once.
// Rows feed columns, columns feed rows, until the whole thing goes quiet.
//
// When it goes quiet I start poking: take each unknown cell, try it filled,
// try it empty, and see what breaks. A value that breaks is out, and any
// cell both tries agree on is in. That poking is what cracks the middle
// puzzles — plain line-solving alone leaves them 98% blank, which I found
// out the embarrassing way.
//
// Only when poking goes quiet too do I guess, and I guess on the line with
// the fewest cells left unknown. If a line has just a few placements left
// I take the whole line at once instead of one cell — one guess that pins
// twenty cells beats twenty guesses.
//
// Two things I deliberately don't do: I never look at the clock, and
// nothing here is random. The search stops when it has spent its counted
// work, not when time runs out, so running it twice writes the same bytes.
// The big 60+ puzzles, honestly, are mostly beyond this — they're
// near-unique random grids, and no amount of poking I tried would crack
// them in budget. So they get a fair shot and then I move on; the small
// and middle ones are where the points are.
//
// Input: puzzle.txt is "<width> <height>", then one line of block lengths
// per row, then one per column; an empty clue is "0". Output: solution.txt,
// one line per row, '#' filled, '.' empty.
//
//   node main.ts   (reads /input, writes /output; MAKEFUN_INPUT_DIR and
//                   MAKEFUN_OUTPUT_DIR stand in when you're not in the grader)

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Anything past this is just "heaps". The capped counts only steer which
// line to guess on — never which cell is forced — so capping can pick a
// worse line but can't force a wrong cell.
const HEAPS = 1000000000;

// A line with this many placements or fewer gets guessed as a whole line:
// each child pins it to one placement, which is worth far more than
// guessing a single cell.
const FEW_PLACEMENTS = 6;

// ---------------------------------------------------------------------------
// Cracking one line, exactly.
//
// Two tables: fwd[j][i] says the first j blocks fit in the first i cells,
// bwd[j][i] says blocks j onwards fit from cell i. A cell is forced filled
// if no placement leaves it empty, forced empty if no placement fills it,
// and if nothing fits at all the line is a contradiction.
// ---------------------------------------------------------------------------

// Scratch space, sized once for the longest line we'll meet and reused
// forever after, so the hot loop never allocates.
let fwdB = new Uint8Array(0);
let bwdB = new Uint8Array(0);
let fwdC = new Float64Array(0);
let bwdC = new Float64Array(0);
let lineBuf = new Uint8Array(0);
let fillScratch = new Float64Array(0);
let diffScratch = new Float64Array(0);
let emptyPref = new Int32Array(0);
let filledPref = new Int32Array(0);

function sizeScratch(maxLen, maxBlocks) {
  const need = (maxBlocks + 1) * (maxLen + 2);
  if (fwdB.length < need) {
    fwdB = new Uint8Array(need);
    bwdB = new Uint8Array(need);
    fwdC = new Float64Array(need);
    bwdC = new Float64Array(need);
  }
  if (lineBuf.length < maxLen) lineBuf = new Uint8Array(maxLen);
  if (fillScratch.length < maxLen) {
    fillScratch = new Float64Array(maxLen);
    diffScratch = new Float64Array(maxLen + 1);
    emptyPref = new Int32Array(maxLen + 1);
    filledPref = new Int32Array(maxLen + 1);
  }
}

const addCap = (a, b) => {
  const s = a + b;
  return s >= HEAPS ? HEAPS : s;
};
const mulCap = (a, b) => {
  const p = a * b;
  return p >= HEAPS ? HEAPS : p;
};

// Crack one line. `forced` comes back 0 = free, 1 = must fill, 2 = must
// leave empty. False means the known cells already contradict the clue.
function crackLine(line, clue, forced) {
  const L = line.length;
  const k = clue.length;
  const W = L + 2;
  const Wf = L + 1;

  // Running counts, so "is there an EMPTY / FILLED in [a, b)" costs nothing.
  emptyPref[0] = 0;
  filledPref[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  const clearOfEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
  const clearOfFilled = (a, b) => filledPref[b] - filledPref[a] === 0;

  // Forward: row 0 is the all-empty prefix, which fits wherever nothing
  // is filled yet. Then each block either leaves the last cell empty or
  // ends exactly here, with a blank cell before it when it isn't the first.
  fwdB[0] = 1;
  for (let i = 1; i <= L; i++) fwdB[i] = clearOfFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const row = j * Wf;
    const prev = (j - 1) * Wf;
    fwdB[row] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = line[i - 1] !== FILLED && fwdB[row + i - 1] === 1;
      const s = i - len;
      if (!ok && s >= 0 && clearOfEmpty(s, i)) {
        if (j === 1) ok = fwdB[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwdB[prev + s - 1] === 1;
      }
      fwdB[row + i] = ok ? 1 : 0;
    }
  }
  if (fwdB[k * Wf + L] !== 1) return false;

  // Backward: same thing from the other end.
  const bk = k * W;
  bwdB[bk + L] = 1;
  for (let i = L - 1; i >= 0; i--) bwdB[bk + i] = clearOfFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const row = j * W;
    const next = (j + 1) * W;
    bwdB[row + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwdB[row + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && clearOfEmpty(i, e)) {
        if (j === k - 1) ok = bwdB[bk + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwdB[next + e + 1] === 1;
      }
      bwdB[row + i] = ok ? 1 : 0;
    }
  }

  // Which cells can be filled: some block covers them. Mark every covered
  // stretch with a difference array — one add per placement instead of one
  // per cell — then sweep it once. Which can be empty: the blocks split
  // around the cell, front part fitting before it and back part after.
  const diff = diffScratch;
  for (let i = 0; i <= L; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!clearOfEmpty(s, s + len)) continue;
      let pre;
      if (j === 0) pre = fwdB[s] === 1;
      else pre = s >= 1 && line[s - 1] !== FILLED && fwdB[j * Wf + s - 1] === 1;
      if (!pre) continue;
      const e = s + len;
      let post;
      if (j === k - 1) post = bwdB[bk + e] === 1;
      else post = e < L && line[e] !== FILLED && bwdB[(j + 1) * W + e + 1] === 1;
      if (!post) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  let cover = 0;
  for (let i = 0; i < L; i++) {
    cover += diff[i];
    const canFill = cover > 0;
    let canEmpty = false;
    if (line[i] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (fwdB[j * Wf + i] === 1 && bwdB[j * W + i + 1] === 1) {
          canEmpty = true;
          break;
        }
      }
    }
    forced[i] = !canEmpty ? FILLED : !canFill ? EMPTY : 0;
  }
  return true;
}

// Weigh a line instead of cracking it: how many placements does it have
// (capped at HEAPS), and per cell, how many of them fill it. Only used to
// choose a guess — the numbers steer, they never decide a cell. `fill` is
// scratch, so read it before the next weigh.
function weighLine(line, clue) {
  const L = line.length;
  const k = clue.length;
  const W = L + 2;
  const Wf = L + 1;

  emptyPref[0] = 0;
  filledPref[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  const clearOfEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;

  fwdC[0] = 1;
  for (let i = 1; i <= L; i++) fwdC[i] = filledPref[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const row = j * Wf;
    const prev = (j - 1) * Wf;
    fwdC[row] = 0;
    for (let i = 1; i <= L; i++) {
      let ways = line[i - 1] !== FILLED ? fwdC[row + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && clearOfEmpty(s, i)) {
        if (j === 1) ways = addCap(ways, fwdC[s]);
        else if (s >= 1 && line[s - 1] !== FILLED) ways = addCap(ways, fwdC[prev + s - 1]);
      }
      fwdC[row + i] = ways;
    }
  }
  const total = fwdC[k * Wf + L];
  if (total === 0) return { ok: false, total: 0, fill: null };

  const bk = k * W;
  bwdC[bk + L] = 1;
  for (let i = L - 1; i >= 0; i--) bwdC[bk + i] = filledPref[L] - filledPref[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const row = j * W;
    const next = (j + 1) * W;
    bwdC[row + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ways = line[i] !== FILLED ? bwdC[row + i + 1] : 0;
      const e = i + len;
      if (e <= L && clearOfEmpty(i, e)) {
        if (j === k - 1) ways = addCap(ways, bwdC[bk + e]);
        else if (e < L && line[e] !== FILLED) ways = addCap(ways, bwdC[next + e + 1]);
      }
      bwdC[row + i] = ways;
    }
  }

  const diff = diffScratch;
  for (let i = 0; i <= L; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!clearOfEmpty(s, s + len)) continue;
      let pre;
      if (j === 0) pre = fwdC[s];
      else if (s >= 1 && line[s - 1] !== FILLED) pre = fwdC[j * Wf + s - 1];
      else continue;
      if (pre === 0) continue;
      const e = s + len;
      let post;
      if (j === k - 1) post = bwdC[bk + e];
      else if (e < L && line[e] !== FILLED) post = bwdC[(j + 1) * W + e + 1];
      else continue;
      if (post === 0) continue;
      const ways = mulCap(pre, post);
      diff[s] = diff[s] + ways >= HEAPS ? HEAPS : diff[s] + ways;
      diff[e] = diff[e] - ways <= -HEAPS ? -HEAPS : diff[e] - ways;
    }
  }
  const fill = fillScratch;
  let run = 0;
  for (let i = 0; i < L; i++) {
    run += diff[i];
    fill[i] = run >= HEAPS ? HEAPS : run < 0 ? 0 : run;
  }
  return { ok: true, total, fill };
}

// Every placement of a line, at most `cap` of them. Only ever called on a
// line that weighing says has few placements, so this stays tiny.
function listPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const out = [];
  const cur = new Uint8Array(L).fill(EMPTY);
  const place = (j, from) => {
    if (out.length >= cap) return;
    if (j === k) {
      for (let i = from; i < L; i++) if (line[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    let rest = 0;
    for (let t = j + 1; t < k; t++) rest += clue[t] + 1;
    for (let s = from; s + len + rest <= L; s++) {
      let blocked = false;
      for (let c = s; c < s + len; c++) {
        if (line[c] === EMPTY) {
          blocked = true;
          break;
        }
      }
      if (blocked) continue;
      let clash = false;
      for (let c = from; c < s; c++) {
        if (line[c] === FILLED) {
          clash = true;
          break;
        }
      }
      if (clash) continue;
      for (let c = s; c < s + len; c++) cur[c] = FILLED;
      place(j + 1, s + len + 1);
      for (let c = s; c < s + len; c++) cur[c] = EMPTY;
      if (out.length >= cap) return;
      // A filled cell sitting at s can only be covered by a block that
      // starts right here, so there's no point looking further right.
      if (line[s] === FILLED) break;
    }
  };
  place(0, 0);
  return out;
}

// Does a finished line's runs match its clue, exactly?
function lineFits(line, clue) {
  let run = 0;
  let b = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === FILLED) {
      run++;
    } else if (run > 0) {
      if (b >= clue.length || clue[b] !== run) return false;
      b++;
      run = 0;
    }
  }
  if (run > 0) {
    if (b >= clue.length || clue[b] !== run) return false;
    b++;
  }
  return b === clue.length;
}

// ---------------------------------------------------------------------------
// One puzzle, and the search over it.
// ---------------------------------------------------------------------------

class Puzzle {
  constructor(width, height, rows, cols) {
    this.w = width;
    this.h = height;
    this.rows = rows;
    this.cols = cols;
    this.n = width * height;
  }
}

class Solver {
  constructor(puzzle, budget) {
    this.p = puzzle;
    this.budget = budget; // line cracks left for this puzzle
    this.work = 0; // line cracks spent
    this.nodes = 0;
    // Cells the last line crack changed, so spreading only re-queues the
    // crossing lines that can actually move.
    this.changedAt = new Int32Array(Math.max(puzzle.w, puzzle.h));
    this.changedCount = 0;
    this.forced = new Uint8Array(Math.max(puzzle.w, puzzle.h));
    // Cells a spread changed, for the poking intersection test.
    this.touched = new Int32Array(puzzle.n);
    this.touchedCount = 0;
    // Poking stamps: which cells one trial changed.
    this.pokeMark = new Int32Array(puzzle.n);
    this.pokeId = 0;
  }

  readLine(grid, isRow, idx, out) {
    const { w, h } = this.p;
    if (isRow) {
      const base = idx * w;
      for (let i = 0; i < w; i++) out[i] = grid[base + i];
      return w;
    }
    for (let i = 0; i < h; i++) out[i] = grid[i * w + idx];
    return h;
  }

  // Crack one line in place: write in whatever every placement agrees on.
  // 'ok' if something changed, 'done' if not, 'bad' on contradiction,
  // 'out' when the budget is spent.
  doLine(grid, isRow, idx) {
    if (this.work >= this.budget) return 'out';
    const { w, h, rows, cols } = this.p;
    const clue = isRow ? rows[idx] : cols[idx];
    const L = isRow ? w : h;
    const line = lineBuf;
    this.readLine(grid, isRow, idx, line);
    this.work++;
    const ok = crackLine(line.subarray(0, L), clue, this.forced);
    if (!ok) return 'bad';
    let changed = 0;
    if (isRow) {
      const base = idx * w;
      for (let i = 0; i < L; i++) {
        const at = base + i;
        if (grid[at] !== UNKNOWN || this.forced[i] === 0) continue;
        grid[at] = this.forced[i];
        this.changedAt[changed++] = i;
        this.touched[this.touchedCount++] = at;
      }
    } else {
      for (let i = 0; i < L; i++) {
        const at = i * w + idx;
        if (grid[at] !== UNKNOWN || this.forced[i] === 0) continue;
        grid[at] = this.forced[i];
        this.changedAt[changed++] = i;
        this.touched[this.touchedCount++] = at;
      }
    }
    this.changedCount = changed;
    return changed > 0 ? 'ok' : 'done';
  }

  // Spread forced cells to a fixed point, starting from the dirty lines.
  // Mutates `grid`. 'solved' | 'stuck' | 'bad' | 'out'.
  spread(grid, dirtyRows, dirtyCols) {
    const { w, h } = this.p;
    this.touchedCount = 0;
    const queue = [];
    const inQueue = new Uint8Array(h + w);
    const pushRow = (y) => {
      if (!inQueue[y]) {
        inQueue[y] = 1;
        queue.push(y);
      }
    };
    const pushCol = (x) => {
      if (!inQueue[h + x]) {
        inQueue[h + x] = 1;
        queue.push(h + x);
      }
    };
    for (const y of dirtyRows) pushRow(y);
    for (const x of dirtyCols) pushCol(x);
    let head = 0;
    while (head < queue.length) {
      if (this.work >= this.budget) return 'out';
      const id = queue[head++];
      inQueue[id] = 0; // free to come back: a crossing line may move it later
      const isRow = id < h;
      const idx = isRow ? id : id - h;
      const state = this.doLine(grid, isRow, idx);
      if (state === 'bad') return 'bad';
      if (state === 'out') return 'out';
      if (state === 'ok') {
        // Only the cells that just changed can move a crossing line.
        if (isRow) {
          for (let n = 0; n < this.changedCount; n++) pushCol(this.changedAt[n]);
        } else {
          for (let n = 0; n < this.changedCount; n++) pushRow(this.changedAt[n]);
        }
      }
    }
    let unknowns = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknowns++;
    if (unknowns === 0) return this.checkGrid(grid) ? 'solved' : 'bad';
    return 'stuck';
  }

  // Every clue against a finished grid. Only called when no cell is
  // unknown, so it's cheap — and it makes 'solved' airtight however the
  // grid got finished.
  checkGrid(grid) {
    const { w, h, rows, cols } = this.p;
    for (let y = 0; y < h; y++) {
      const line = lineBuf;
      this.readLine(grid, true, y, line);
      if (!lineFits(line.subarray(0, w), rows[y])) return false;
    }
    for (let x = 0; x < w; x++) {
      const line = lineBuf;
      this.readLine(grid, false, x, line);
      if (!lineFits(line.subarray(0, h), cols[x])) return false;
    }
    return true;
  }

  // One poke over the unknown cells: try each both ways, fix what breaks,
  // and fix what both tries agree on. Returns how many cells got fixed,
  // -2 if a try solves the grid outright, -1 on contradiction, -3 when
  // the budget runs out mid-poke.
  poke(grid) {
    const { w, h } = this.p;
    let fixed = 0;
    const dirtyRows = new Set();
    const dirtyCols = new Set();
    const mark = this.pokeMark;
    // One try's changed cells, copied aside before the next try runs.
    const snapA = new Int32Array(grid.length);
    const snapB = new Int32Array(grid.length);
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (this.work >= this.budget) return -3;
      const id = ++this.pokeId; // stamps belong to one poked cell, not the pass
      const y = Math.floor(cell / w);
      const x = cell % w;
      const tries = [];
      const snaps = [snapA, snapB];
      let bad = 0;
      let solvedTry = -1;
      for (let t = 0; t < 2; t++) {
        const value = t === 0 ? FILLED : EMPTY;
        const trial = grid.slice();
        trial[cell] = value;
        const st = this.spread(trial, [y], [x]);
        if (st === 'out') return -3;
        if (st === 'bad') {
          bad++;
          tries.push(null);
          continue;
        }
        const snap = snaps[t];
        const n = this.touchedCount;
        for (let i = 0; i < n; i++) snap[i] = this.touched[i];
        tries.push({ grid: trial, changed: snap, n });
        if (st === 'solved') solvedTry = t;
      }
      if (solvedTry >= 0) {
        grid.set(tries[solvedTry].grid);
        return -2;
      }
      if (bad === 2) return -1;
      if (bad === 1) {
        // One side breaks: the other side's whole grid is the new truth.
        const good = tries[0] ?? tries[1];
        grid.set(good.grid);
        fixed++;
        for (let i = 0; i < good.n; i++) {
          const at = good.changed[i];
          dirtyRows.add(Math.floor(at / w));
          dirtyCols.add(at % w);
        }
        continue;
      }
      // Both sides hold: keep the cells they agree on. Only cells a try
      // actually touched can newly agree, so compare those, not the grid.
      const [a, b] = tries;
      for (let i = 0; i < a.n; i++) mark[a.changed[i]] = id;
      for (let i = 0; i < b.n; i++) {
        const at = b.changed[i];
        if (mark[at] !== id) continue;
        if (grid[at] === UNKNOWN && a.grid[at] === b.grid[at]) {
          grid[at] = a.grid[at];
          fixed++;
          dirtyRows.add(Math.floor(at / w));
          dirtyCols.add(at % w);
        }
      }
    }
    if (fixed > 0) {
      const st = this.spread(grid, [...dirtyRows], [...dirtyCols]);
      if (st === 'out') return -3;
      if (st === 'bad') return -1;
      if (st === 'solved') return -2;
    }
    return fixed;
  }

  // Settle a grid: spread, then poke until nothing moves (a few rounds at
  // most). 'solved' | 'stuck' | 'bad' | 'out'.
  settle(grid) {
    const { w, h } = this.p;
    const allRows = Array.from({ length: h }, (_, y) => y);
    const allCols = Array.from({ length: w }, (_, x) => x);
    let st = this.spread(grid, allRows, allCols);
    if (st !== 'stuck') return st;
    for (let round = 0; round < 4; round++) {
      if (this.work >= this.budget) return 'out';
      const fixed = this.poke(grid);
      if (fixed === -2) return 'solved';
      if (fixed === -1) return 'bad';
      if (fixed === -3) return 'out';
      if (fixed === 0) return 'stuck';
      st = this.spread(grid, allRows, allCols);
      if (st !== 'stuck') return st;
    }
    return 'stuck';
  }

  // Pick the guess: the line with the fewest cells still unknown, its
  // most torn cell, guessed its majority value first — or, when the line
  // has only a few placements, the whole line at once.
  pickGuess(grid) {
    const { w, h, rows, cols } = this.p;
    let fewest = Infinity;
    let bestRow = true;
    let bestIdx = 0;
    for (let y = 0; y < h; y++) {
      let n = 0;
      for (let x = 0; x < w; x++) if (grid[y * w + x] === UNKNOWN) n++;
      if (n > 0 && n < fewest) {
        fewest = n;
        bestRow = true;
        bestIdx = y;
      }
    }
    for (let x = 0; x < w; x++) {
      let n = 0;
      for (let y = 0; y < h; y++) if (grid[y * w + x] === UNKNOWN) n++;
      if (n > 0 && n < fewest) {
        fewest = n;
        bestRow = false;
        bestIdx = x;
      }
    }
    if (fewest === Infinity) return null;
    const clue = bestRow ? rows[bestIdx] : cols[bestIdx];
    const L = bestRow ? w : h;
    const line = lineBuf;
    this.readLine(grid, bestRow, bestIdx, line);
    this.work++;
    const weighed = weighLine(line.subarray(0, L), clue);
    if (!weighed.ok) return { kind: 'bad' };
    if (weighed.total <= FEW_PLACEMENTS) {
      const options = listPlacements(line.subarray(0, L), clue, FEW_PLACEMENTS + 1);
      if (options.length > 1 && options.length <= FEW_PLACEMENTS) {
        return { kind: 'place', isRow: bestRow, idx: bestIdx, options };
      }
    }
    // The most torn cell of the line: the one whose placements split most
    // evenly. Guess the side that shows up more often.
    let cell = -1;
    let cellSplit = -1;
    let cellFirst = FILLED;
    for (let i = 0; i < L; i++) {
      if (line[i] !== UNKNOWN) continue;
      const f = weighed.fill[i];
      const e = weighed.total - f;
      const split = f < e ? f : e;
      if (split > cellSplit) {
        cellSplit = split;
        cell = i;
        cellFirst = f >= e ? FILLED : EMPTY;
      }
    }
    if (cell < 0) return null;
    const at = bestRow ? bestIdx * w + cell : cell * w + bestIdx;
    return { kind: 'cell', cell: at, first: cellFirst };
  }

  // Depth-first search on an explicit stack, so a deep tree never blows
  // the call stack. A frame holds a settled grid and what to try next.
  hunt(start) {
    const { w, h } = this.p;
    const stack = [{ grid: start, stage: 0, branch: null, tried: 0 }];
    while (stack.length > 0) {
      if (this.work >= this.budget) return null;
      if (this.nodes > 400000) return null;
      const frame = stack[stack.length - 1];
      if (frame.stage === 0) {
        this.nodes++;
        const state = this.settle(frame.grid);
        if (state === 'solved') return frame.grid;
        if (state === 'bad' || state === 'out') {
          stack.pop();
          continue;
        }
        const branch = this.pickGuess(frame.grid);
        if (!branch || branch.kind === 'bad') {
          stack.pop();
          continue;
        }
        frame.branch = branch;
        frame.stage = 1;
        frame.tried = 0;
      } else {
        const b = frame.branch;
        if (b.kind === 'place') {
          if (frame.tried >= b.options.length) {
            stack.pop();
            continue;
          }
          const option = b.options[frame.tried++];
          const child = frame.grid.slice();
          if (b.isRow) {
            const base = b.idx * w;
            for (let i = 0; i < w; i++) child[base + i] = option[i];
          } else {
            for (let i = 0; i < h; i++) child[i * w + b.idx] = option[i];
          }
          stack.push({ grid: child, stage: 0, branch: null, tried: 0 });
        } else {
          if (frame.tried >= 2) {
            stack.pop();
            continue;
          }
          const value = frame.tried === 0 ? b.first : 3 - b.first;
          frame.tried++;
          const child = frame.grid.slice();
          child[b.cell] = value;
          stack.push({ grid: child, stage: 0, branch: null, tried: 0 });
        }
      }
    }
    return null;
  }

  go() {
    return this.hunt(new Uint8Array(this.p.n)); // everything UNKNOWN
  }
}

// ---------------------------------------------------------------------------
// Reading the puzzles in, writing the answers out.
// ---------------------------------------------------------------------------

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return new Puzzle(width, height, rows, cols);
}

function showGrid(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.h; y++) {
    let row = '';
    for (let x = 0; x < puzzle.w; x++) {
      row += grid[y * puzzle.w + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// How much work one puzzle gets, in line cracks — a cap, not a spend, since
// a puzzle that solves early stops early. Sized by tier, from what the
// practice set and fresh drawn sets actually needed, and capped so the
// whole set can never run near the 60 s wall however hard the draw is:
// small puzzles settle in a few hundred cracks; the 40–50 tier needs up to
// ~75k (its poking collapses it); the 60–70 tier gets a fair shot at an
// easy collapse, but no puzzle is worth the whole wall.
function allowanceFor(puzzle) {
  const n = puzzle.n;
  if (n < 1000) return 20000;
  if (n < 2500) return 100000;
  return 50000;
}

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  const puzzles = ids.map((id) => ({
    id,
    puzzle: readPuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8')),
  }));
  const maxLen = Math.max(...puzzles.map(({ puzzle: p }) => Math.max(p.w, p.h)));
  const maxBlocks = Math.max(
    ...puzzles.flatMap(({ puzzle: p }) => [...p.rows, ...p.cols].map((c) => c.length)),
  );
  sizeScratch(maxLen, maxBlocks);

  // Smallest first: bank the cheap puzzles, then spend what's left on the
  // big ones. The order only changes how work is split, never the answers.
  const order = [...puzzles].sort((a, b) => a.puzzle.n - b.puzzle.n || (a.id < b.id ? -1 : 1));
  for (const { id, puzzle } of order) {
    const solver = new Solver(puzzle, allowanceFor(puzzle));
    const solved = solver.go();
    const grid = solved ?? new Uint8Array(puzzle.n);
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), showGrid(puzzle, grid));
  }
}

main();
