// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// One program answers 10 instances in a single run (60s wall, 1 CPU, 512MB, no network).
//
// Method: exact per-line placement DP (forward/backward passes) gives every cell the
// line solver alone settles; dirty-queue propagation runs it to a fixed point; a full
// probing pass at the root tries every unknown cell both ways and keeps what both
// trials agree on; then deterministic depth-first search branches on whole-line
// placements (the line with the fewest valid placements, ties broken by fewest
// unknowns, then row-major order), falling back to single-cell branching on the
// most-constrained line. FILLED is tried first (planted density is ~0.5 and up).
//
// Determinism: every choice is a fixed function of the puzzle and the work done so
// far. The wall budget is enforced by WORK (counted line solves and placement
// counts), never by the clock: the program never reads the time, the environment
// (beyond the sanctioned input/output directory variables, as the kit starter does),
// or any file outside /input and /output. Two runs on one set write the same bytes.
//
// If a puzzle is not solved within its work budget, its best-known grid is written
// (known cells kept, the rest empty): a validly formatted answer that scores 0 for
// that instance but keeps the entry's "every instance answered" gate.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budgets (counted line solves + placement counts; see above). The global cap
// bounds the whole run; per-puzzle caps scale with size. Puzzles are solved
// smallest-first so the cheap points are banked before the hard ones spend work.
const GLOBAL_WORK = 500000;
const capForArea = (area: number): number =>
  area <= 625 ? 60000 : area <= 2500 ? 200000 : 300000;

// ---- scratch buffers, reused by every line solve (max line 70, blocks <= 35) ----
const MAXL = 128;
const MAXK = 64;
const S = {
  eb: new Int32Array(MAXL + 1),
  fb: new Int32Array(MAXL + 1),
  fwd: new Uint8Array(MAXK * (MAXL + 1)),
  fwdC: new Int32Array(MAXK * (MAXL + 1)),
  bwd: new Uint8Array(MAXK * (MAXL + 2)),
  canEmpty: new Uint8Array(MAXL),
  fillMark: new Int32Array(MAXL + 1),
};

type Clue = number[];
type Puzzle = { width: number; height: number; rows: Clue[]; cols: Clue[] };

// Forward pass: fwd[j*(L+1)+i] = first j blocks fit in [0,i) with a valid cut at i.
// fwdC counts the placements (capped at cap+1); returns the total placement count.
function fwdPass(line: Int8Array, clue: Clue, cap: number): number {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const { eb, fb, fwd, fwdC } = S;
  eb[0] = 0;
  fb[0] = 0;
  for (let i = 0; i < L; i++) {
    eb[i + 1] = eb[i] + (line[i] === EMPTY ? 1 : 0);
    fb[i + 1] = fb[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => eb[b] - eb[a] === 0;
  const noFilled = (a: number, b: number): boolean => fb[b] - fb[a] === 0;
  for (let i = 0; i <= L; i++) {
    const v = noFilled(0, i) ? 1 : 0;
    fwd[i] = v;
    fwdC[i] = v;
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W;
    const prev = (j - 1) * W;
    fwd[base] = 0;
    fwdC[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      let cnt = 0;
      if (fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) {
        ok = 1;
        cnt += fwdC[base + i - 1]!;
      }
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) {
          if (fwd[s] === 1) {
            ok = 1;
            cnt += fwdC[s]!;
          }
        } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) {
          ok = 1;
          cnt += fwdC[prev + s - 1]!;
        }
      }
      fwd[base + i] = ok;
      fwdC[base + i] = cnt > cap ? cap + 1 : cnt;
    }
  }
  return fwdC[k * W + L]!;
}

function bwdPass(line: Int8Array, clue: Clue): void {
  const L = line.length;
  const k = clue.length;
  const W = L + 2;
  const { eb, fb, bwd } = S;
  const noEmpty = (a: number, b: number): boolean => eb[b] - eb[a] === 0;
  const noFilled = (a: number, b: number): boolean => fb[b] - fb[a] === 0;
  for (let i = 0; i <= L; i++) bwd[k * W + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W;
    bwd[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1] === 1) ok = 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) {
          if (bwd[k * W + e] === 1) ok = 1;
        } else if (e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1) ok = 1;
      }
      bwd[base + i] = ok;
    }
  }
}

// Exact line solve: writes the cells every valid placement agrees on into `out`.
// Returns false when no placement fits the known cells (a contradiction).
function solveLine(line: Int8Array, clue: Clue, out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  if (fwdPass(line, clue, 1) === 0) return false;
  bwdPass(line, clue);
  const W1 = L + 1;
  const W2 = L + 2;
  const { fwd, bwd, canEmpty, fillMark, eb } = S;
  const noEmpty = (a: number, b: number): boolean => eb[b] - eb[a] === 0;
  canEmpty.fill(0, 0, L);
  fillMark.fill(0, 0, L + 1);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left =
        j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]!++;
      fillMark[e]!--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c]!;
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Number of valid placements of a line (capped at cap+1).
function countPlacements(line: Int8Array, clue: Clue, cap: number): number {
  return fwdPass(line, clue, cap);
}

// All valid placements of a line (call only when the count is known small).
// Each placement is a full line: FILLED/EMPTY only, consistent with the known cells.
function enumPlacements(line: Int8Array, clue: Clue): Int8Array[] {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  fwdPass(line, clue, 1);
  const { fwd, eb } = S;
  const noEmpty = (a: number, b: number): boolean => eb[b] - eb[a] === 0;
  const out: Int8Array[] = [];
  const cur = new Int8Array(L);
  const rec = (j: number, i: number): void => {
    if (j === 0) {
      for (let t = 0; t < i; t++) cur[t] = EMPTY;
      out.push(cur.slice());
      return;
    }
    if (i > 0 && line[i - 1] !== FILLED && fwd[j * W + i - 1] === 1) {
      cur[i - 1] = EMPTY;
      rec(j, i - 1);
    }
    const len = clue[j - 1]!;
    const s = i - len;
    if (s >= 0 && noEmpty(s, i)) {
      if (j === 1) {
        if (fwd[s] === 1) {
          for (let t = 0; t < s; t++) cur[t] = EMPTY;
          for (let t = s; t < i; t++) cur[t] = FILLED;
          out.push(cur.slice());
        }
      } else if (s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W + s - 1] === 1) {
        cur[s - 1] = EMPTY;
        for (let t = s; t < i; t++) cur[t] = FILLED;
        rec(j - 1, s - 1);
      }
    }
  };
  rec(k, L);
  return out;
}

function lineClue(cells: Int8Array | number[]): Clue {
  const out: Clue = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(puzzle: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a: Clue, b: Clue): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    const col: number[] = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]!);
    if (!same(lineClue(col), cols[x]!)) return false;
  }
  return true;
}

type Work = { n: number };
type Status = 'solved' | 'stuck' | 'contradiction';

// Propagation to a fixed point on `grid` (mutated). Only dirty lines are solved;
// a line that gains a cell marks the crossing lines dirty. Work counts line solves.
function propagate(
  puzzle: Puzzle,
  grid: Int8Array,
  budget: number,
  work: Work,
  dirtyRowsIn?: Uint8Array,
  dirtyColsIn?: Uint8Array,
): { status: Status } {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRowsIn ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyColsIn ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x]!;
        if (rowBuf[x] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (++work.n > budget) return { status: 'stuck' };
      if (!solveLine(rowBuf, rows[y]!, rowOut)) return { status: 'contradiction' };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x]!;
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x]!;
        if (colBuf[y] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (++work.n > budget) return { status: 'stuck' };
      if (!solveLine(colBuf, cols[x]!, colOut)) return { status: 'contradiction' };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y]!;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return { status: 'stuck' };
  }
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction' };
}

// Root probing: every unknown cell tried both ways; a value that contradicts is
// ruled out (the other trial's grid is adopted wholesale), cells both trials agree
// on are set; repeats until a full pass moves nothing.
function probeRoot(puzzle: Puzzle, grid: Int8Array, budget: number, work: Work): { status: Status } {
  let r = propagate(puzzle, grid, budget, work);
  if (r.status !== 'stuck' || work.n > budget) return r;
  const { width: W, height: H } = puzzle;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work.n > budget) return { status: 'stuck' };
      const trials: { g: Int8Array; status: Status }[] = [];
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[cell] = v;
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        dr[(cell / W) | 0] = 1;
        dc[cell % W] = 1;
        const rr = propagate(puzzle, g, budget, work, dr, dc);
        trials.push({ g, status: rr.status });
        if (rr.status === 'solved') {
          grid.set(g);
          return { status: 'solved' };
        }
      }
      const [a, b] = trials as [{ g: Int8Array; status: Status }, { g: Int8Array; status: Status }];
      if (a.status === 'contradiction' && b.status === 'contradiction') {
        return { status: 'contradiction' };
      }
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.g);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.g);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.g[i] !== UNKNOWN && a.g[i] === b.g[i]) {
            grid[i] = a.g[i]!;
            changed = true;
          }
        }
        if (changed) {
          const rr = propagate(puzzle, grid, budget, work);
          if (rr.status !== 'stuck') return rr;
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck' };
}

type Branch =
  | { type: 'line'; kind: 'row' | 'col'; idx: number; placements: Int8Array[] }
  | { type: 'cell'; cell: number };

// Branch choice: the line with the fewest valid placements (<= 32) among lines
// with at most 16 unknowns; ties go to fewer unknowns, then row-major order.
// Falls back to the first unknown cell of the most-constrained line.
function chooseBranch(puzzle: Puzzle, grid: Int8Array, work: Work): Branch {
  const { width: W, height: H, rows, cols } = puzzle;
  const lineBuf = new Int8Array(Math.max(W, H));
  let best: { kind: 'row' | 'col'; idx: number; count: number; unk: number } | null = null;
  const consider = (
    kind: 'row' | 'col',
    idx: number,
    clue: Clue,
    len: number,
    get: (t: number) => number,
  ): void => {
    let unk = 0;
    for (let t = 0; t < len; t++) {
      const v = get(t);
      lineBuf[t] = v;
      if (v === UNKNOWN) unk++;
    }
    if (unk === 0 || unk > 16) return;
    if (best && unk > best.unk + 6) return;
    const cnt = countPlacements(lineBuf.subarray(0, len), clue, 32);
    work.n += 1;
    if (cnt > 1 && cnt <= 32 && (!best || cnt < best.count || (cnt === best.count && unk < best.unk))) {
      best = { kind, idx, count: cnt, unk };
    }
  };
  for (let y = 0; y < H; y++) consider('row', y, rows[y]!, W, (x) => grid[y * W + x]!);
  for (let x = 0; x < W; x++) consider('col', x, cols[x]!, H, (y) => grid[y * W + x]!);
  if (best) {
    const len = best.kind === 'row' ? W : H;
    const clue = best.kind === 'row' ? rows[best.idx]! : cols[best.idx]!;
    for (let t = 0; t < len; t++) {
      lineBuf[t] = best.kind === 'row' ? grid[best.idx * W + t]! : grid[t * W + best.idx]!;
    }
    const placements = enumPlacements(lineBuf.subarray(0, len), clue);
    work.n += 1;
    return { type: 'line', kind: best.kind, idx: best.idx, placements };
  }
  let cell = -1;
  let bestN = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let f = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (f < 0) f = y * W + x;
      }
    }
    if (n > 0 && n < bestN) {
      bestN = n;
      cell = f;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let f = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (f < 0) f = y * W + x;
      }
    }
    if (n > 0 && n < bestN) {
      bestN = n;
      cell = f;
    }
  }
  return { type: 'cell', cell };
}

// Solve one puzzle within `budget` work. Returns the best grid found (solved or
// partial), whether it is a verified solution, and the work actually spent.
function solvePuzzle(
  puzzle: Puzzle,
  budget: number,
): { grid: Int8Array; solved: boolean; work: number } {
  const work: Work = { n: 0 };
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const pr = probeRoot(puzzle, grid, budget, work);
  if (pr.status === 'solved') return { grid, solved: true, work: work.n };
  if (pr.status === 'contradiction' || work.n > budget) return { grid, solved: false, work: work.n };
  let out = false;
  const visit = (g: Int8Array): Int8Array | null => {
    if (out) return null;
    const r = propagate(puzzle, g, budget, work);
    if (work.n > budget) {
      out = true;
      return null;
    }
    if (r.status === 'contradiction') return null;
    if (r.status === 'solved') return g;
    const br = chooseBranch(puzzle, g, work);
    if (br.type === 'line') {
      const { width: W } = puzzle;
      for (const pl of br.placements) {
        const g2 = g.slice();
        if (br.kind === 'row') {
          for (let x = 0; x < W; x++) g2[br.idx * W + x] = pl[x]!;
        } else {
          for (let y = 0; y < puzzle.height; y++) g2[y * W + br.idx] = pl[y]!;
        }
        const s = visit(g2);
        if (s) return s;
        if (out) return null;
      }
      return null;
    }
    for (const v of [FILLED, EMPTY]) {
      const g2 = g.slice();
      g2[br.cell] = v;
      const s = visit(g2);
      if (s) return s;
      if (out) return null;
    }
    return null;
  };
  const sol = visit(grid);
  return { grid: sol ?? grid, solved: sol !== null, work: work.n };
}

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): Clue => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height!).map(clue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  return { width: width!, height: height!, rows, cols };
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const { width: W, height: H } = puzzle;
  const out: string[] = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += grid[y * W + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ---- run: solve the set smallest-first under one shared work budget ----
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({
  id,
  puzzle: readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')),
}));
puzzles.sort(
  (a, b) =>
    a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height ||
    (a.id < b.id ? -1 : 1),
);
let spent = 0;
for (const { id, puzzle } of puzzles) {
  const remaining = GLOBAL_WORK - spent;
  if (remaining <= 0) {
    const empty = new Int8Array(puzzle.width * puzzle.height);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, empty));
    continue;
  }
  const budget = Math.min(capForArea(puzzle.width * puzzle.height), remaining);
  const { grid, work } = solvePuzzle(puzzle, budget);
  spent += work;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
