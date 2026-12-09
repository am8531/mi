/**
 * Neural Tic-Tac-Toe Policy & Value Brain (Pure TypeScript Float32Array)
 * -----------------------------------------------------------------------
 * Architecture (~17,258 trainable Float32Array parameters):
 *  - Input (30 floats): 9 cells x one-hot [empty, X, O] (27) + [miTurn, mischief, ruleAbiding] (3)
 *  - Hidden1: Dense(30 -> 112) + ReLU  (3,472 params)
 *  - Hidden2: Dense(112 -> 112) + ReLU (12,656 params)
 *  - Policy Head: Dense(112 -> 9) + masked Softmax (1,017 params)
 *  - Value Head:  Dense(112 -> 1) + tanh win-prob  (113 params)
 *  Total = 17,258 trainable Float32Array parameters!
 *
 * Pre-trained via fast offline self-play + tactical teacher (~120ms), continues learning
 * via TD/policy updates after every human game, reads 3x3 canvas cells offline, and
 * supports playful mischievous outside-the-grid cheating that fades when scolded!
 */

export const GAME_IN_DIM = 30;
export const GAME_H1_DIM = 112;
export const GAME_H2_DIM = 112;
export const GAME_OUT_POLICY = 9;

export type CellMark = 'empty' | 'X' | 'O';
export type GameWinner = 'X' | 'O' | 'draw' | null;

export interface GameMoveDecision {
  cellIndex: number; // 0..8 (-1 if cheating outside grid or board full)
  cheatOutside: boolean;
  policyProbs: number[]; // 9 probs summing to 1 over legal cells
  predictedValue: number; // -1 (losing) .. +1 (winning) for Mi ('O')
}

export interface GameTraceStep {
  board: CellMark[];
  chosenCell: number;
  mischief: number;
}

export interface GameStats {
  wins: number; // Mi ('O') wins
  losses: number; // User ('X') wins
  draws: number;
  cheatedCount: number;
  ruleAbidingScore: number; // 0..1 (higher = follows rules even when mischievous)
  learningUpdates: number;
}

export interface SerializedGameNet {
  version: 1;
  w1: number[];
  b1: number[];
  w2: number[];
  b2: number[];
  wPol: number[];
  bPol: number[];
  wVal: number[];
  bVal: number[];
  stats: GameStats;
  lastPolicyHeatmap: number[];
  frozenLayers: string[];
}

const WIN_LINES: ReadonlyArray<[number, number, number]> = [
  [0, 1, 2],
  [3, 4, 5],
  [6, 7, 8],
  [0, 3, 6],
  [1, 4, 7],
  [2, 5, 8],
  [0, 4, 8],
  [2, 4, 6],
];

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function createMulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function checkTicTacToeWinner(board: readonly CellMark[]): GameWinner {
  for (const [a, b, c] of WIN_LINES) {
    if (board[a] !== 'empty' && board[a] === board[b] && board[b] === board[c]) {
      return board[a];
    }
  }
  if (board.every((c) => c !== 'empty')) return 'draw';
  return null;
}

/** Fast memoized minimax oracle used ONLY during offline self-play pre-training */
const minimaxCache = new Map<string, number>();

function minimaxScore(board: CellMark[], turn: 'X' | 'O'): number {
  const win = checkTicTacToeWinner(board);
  if (win === 'O') return 1;
  if (win === 'X') return -1;
  if (win === 'draw') return 0;

  const key = `${turn}:${board.map((c) => (c === 'empty' ? '.' : c)).join('')}`;
  const cached = minimaxCache.get(key);
  if (cached !== undefined) return cached;

  let best = turn === 'O' ? -2 : 2;
  for (let i = 0; i < 9; i++) {
    if (board[i] !== 'empty') continue;
    board[i] = turn;
    const score = minimaxScore(board, turn === 'O' ? 'X' : 'O');
    board[i] = 'empty';
    if (turn === 'O' ? score > best : score < best) best = score;
  }
  minimaxCache.set(key, best);
  return best;
}

function findOptimalMovesForO(board: CellMark[]): { bestCells: number[]; value: number } {
  let bestVal = -2;
  let bestCells: number[] = [];
  for (let i = 0; i < 9; i++) {
    if (board[i] !== 'empty') continue;
    board[i] = 'O';
    const v = minimaxScore(board, 'X');
    board[i] = 'empty';
    if (v > bestVal) {
      bestVal = v;
      bestCells = [i];
    } else if (v === bestVal) {
      bestCells.push(i);
    }
  }
  return { bestCells, value: bestVal === -2 ? 0 : bestVal };
}

/**
 * Pure-TS offline 3x3 board scanner from an ink intensity grid [0..1] of size `size x size`.
 * Matches inkEngine's `stampTemplate('grid')` coordinates: outer box [0.16..0.84], cell width ~0.2267.
 * Distinguishes 'empty', 'X' (high center ink + diagonal energy), and 'O' (ring ink > hollow center).
 */
export function readTicTacToeBoardFromInkGrid(
  inkGrid: Float32Array,
  size: number,
  knownMiOCells: ReadonlySet<number> = new Set(),
): CellMark[] {
  const board: CellMark[] = new Array(9).fill('empty');
  // Matches inkEngine.ts drawStampGrid: dividers at 0.36 and 0.64 -> cell span 0.28, grid [0.08..0.92]
  const gridMin = 0.08;
  const gridSpan = 0.84;
  const cellSpan = gridSpan / 3;

  for (let cell = 0; cell < 9; cell++) {
    if (knownMiOCells.has(cell)) {
      board[cell] = 'O';
      continue;
    }
    const col = cell % 3;
    const row = Math.floor(cell / 3);
    // Inset well inside each cell so the hand-drawn grid border lines at 0.36/0.64 are never sampled!
    const margin = cellSpan * 0.2;
    const x0 = Math.floor((gridMin + col * cellSpan + margin) * size);
    const x1 = Math.ceil((gridMin + (col + 1) * cellSpan - margin) * size);
    const y0 = Math.floor((gridMin + row * cellSpan + margin) * size);
    const y1 = Math.ceil((gridMin + (row + 1) * cellSpan - margin) * size);

    const w = Math.max(1, x1 - x0);
    const h = Math.max(1, y1 - y0);
    const cx = (x0 + x1) * 0.5;
    const cy = (y0 + y1) * 0.5;
    const half = Math.min(w, h) * 0.5;

    let totalInk = 0;
    let totalCount = 0;
    let centerInk = 0;
    let centerCount = 0;
    let ringInk = 0;
    let ringCount = 0;
    let diagInk = 0;
    let diagCount = 0;

    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        if (x < 0 || x >= size || y < 0 || y >= size) continue;
        const val = inkGrid[y * size + x] ?? 0;
        totalInk += val;
        totalCount++;

        const nx = (x - cx) / Math.max(1, half);
        const ny = (y - cy) / Math.max(1, half);
        const r = Math.hypot(nx, ny);
        if (r < 0.34) {
          centerInk += val;
          centerCount++;
        } else if (r >= 0.45 && r <= 0.88) {
          ringInk += val;
          ringCount++;
        }
        if (Math.abs(Math.abs(nx) - Math.abs(ny)) < 0.22 && r < 0.85) {
          diagInk += val;
          diagCount++;
        }
      }
    }

    const avgInk = totalCount > 0 ? totalInk / totalCount : 0;
    if (avgInk < 0.025) {
      board[cell] = 'empty';
      continue;
    }

    const centerDensity = centerCount > 0 ? centerInk / centerCount : 0;
    const ringDensity = ringCount > 0 ? ringInk / ringCount : 0;
    const diagDensity = diagCount > 0 ? diagInk / diagCount : 0;

    // 'O' has a hollow center (ringDensity substantially higher than centerDensity)
    // 'X' crosses directly through the center along both diagonals
    if (ringDensity > centerDensity * 1.45 && centerDensity < 0.09) {
      board[cell] = 'O';
    } else if (centerDensity >= 0.045 || diagDensity > ringDensity * 1.1) {
      board[cell] = 'X';
    } else {
      board[cell] = 'X'; // default newly drawn user mark is X
    }
  }

  return board;
}

/** Reads a stamped 3x3 grid directly from an HTMLCanvasElement offline */
export function readTicTacToeBoardFromCanvas(
  canvas: HTMLCanvasElement,
  knownMiOCells: ReadonlySet<number> = new Set(),
): CellMark[] {
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx || canvas.width <= 0 || canvas.height <= 0) {
    return new Array(9).fill('empty');
  }
  const sampleSize = 180;
  const tmp = document.createElement('canvas');
  tmp.width = sampleSize;
  tmp.height = sampleSize;
  const tctx = tmp.getContext('2d', { willReadFrequently: true });
  if (!tctx) return new Array(9).fill('empty');
  // Composite transparent floor canvas onto bright paper cream so empty pixels are never mistaken for black ink!
  tctx.fillStyle = '#faf9f5';
  tctx.fillRect(0, 0, sampleSize, sampleSize);
  tctx.drawImage(canvas, 0, 0, sampleSize, sampleSize);
  const rgba = tctx.getImageData(0, 0, sampleSize, sampleSize).data;

  const inkGrid = new Float32Array(sampleSize * sampleSize);
  for (let i = 0; i < sampleSize * sampleSize; i++) {
    const p = i * 4;
    const lum = (rgba[p] * 0.299 + rgba[p + 1] * 0.587 + rgba[p + 2] * 0.114) / 255;
    inkGrid[i] = lum < 0.72 ? clamp((0.85 - lum) / 0.65, 0, 1) : 0;
  }
  return readTicTacToeBoardFromInkGrid(inkGrid, sampleSize, knownMiOCells);
}

export class MiGameNet {
  // 30 -> 112 -> 112 -> Policy(9) + Value(1) = 17,258 trainable params
  public w1 = new Float32Array(GAME_H1_DIM * GAME_IN_DIM); // 3,360
  public b1 = new Float32Array(GAME_H1_DIM); // 112
  public w2 = new Float32Array(GAME_H2_DIM * GAME_H1_DIM); // 12,544
  public b2 = new Float32Array(GAME_H2_DIM); // 112
  public wPol = new Float32Array(GAME_OUT_POLICY * GAME_H2_DIM); // 1,008
  public bPol = new Float32Array(GAME_OUT_POLICY); // 9
  public wVal = new Float32Array(1 * GAME_H2_DIM); // 112
  public bVal = new Float32Array(1); // 1

  public stats: GameStats = {
    wins: 0,
    losses: 0,
    draws: 0,
    cheatedCount: 0,
    ruleAbidingScore: 0.42,
    learningUpdates: 0,
  };
  public lastPolicyHeatmap: number[] = [
    0.11, 0.08, 0.11, 0.08, 0.24, 0.08, 0.11, 0.08, 0.11,
  ];
  public frozenLayers = new Set<string>();

  private inBuf = new Float32Array(GAME_IN_DIM);
  private h1Buf = new Float32Array(GAME_H1_DIM);
  private h2Buf = new Float32Array(GAME_H2_DIM);
  private polLogits = new Float32Array(GAME_OUT_POLICY);
  private polProbs = new Float32Array(GAME_OUT_POLICY);
  private rng = createMulberry32(91337);
  private undoStack: Array<{
    w1: Float32Array;
    w2: Float32Array;
    wPol: Float32Array;
    wVal: Float32Array;
  }> = [];

  constructor(seed = 91337) {
    this.initWeights(seed);
    this.bootstrapSelfPlay(420);
  }

  public getParamCount(): number {
    return (
      this.w1.length +
      this.b1.length +
      this.w2.length +
      this.b2.length +
      this.wPol.length +
      this.bPol.length +
      this.wVal.length +
      this.bVal.length
    );
  }

  public initWeights(seed = 91337): void {
    const r = createMulberry32(seed);
    const init = (arr: Float32Array, scale: number) => {
      for (let i = 0; i < arr.length; i++) arr[i] = (r() * 2 - 1) * scale;
    };
    init(this.w1, Math.sqrt(2 / GAME_IN_DIM));
    init(this.w2, Math.sqrt(2 / GAME_H1_DIM));
    init(this.wPol, Math.sqrt(1.5 / GAME_H2_DIM));
    init(this.wVal, Math.sqrt(1.5 / GAME_H2_DIM));
    this.b1.fill(0.02);
    this.b2.fill(0.02);
    this.bPol.fill(0);
    this.bVal.fill(0);
  }

  private encodeBoard(
    board: readonly CellMark[],
    mischief = 0.25,
  ): Float32Array {
    this.inBuf.fill(0);
    for (let i = 0; i < 9; i++) {
      const base = i * 3;
      const cell = board[i];
      if (cell === 'empty') this.inBuf[base] = 1;
      else if (cell === 'X') this.inBuf[base + 1] = 1;
      else this.inBuf[base + 2] = 1;
    }
    this.inBuf[27] = 1; // Mi ('O') to move
    this.inBuf[28] = clamp(mischief, 0, 1);
    this.inBuf[29] = clamp(this.stats.ruleAbidingScore, 0, 1);
    return this.inBuf;
  }

  public forward(
    board: readonly CellMark[],
    mischief = 0.25,
  ): { probs: Float32Array; value: number } {
    const x = this.encodeBoard(board, mischief);

    for (let i = 0; i < GAME_H1_DIM; i++) {
      let s = this.b1[i];
      const off = i * GAME_IN_DIM;
      for (let j = 0; j < GAME_IN_DIM; j++) s += this.w1[off + j] * x[j];
      this.h1Buf[i] = s > 0 ? s : s * 0.05; // LeakyReLU
    }

    for (let i = 0; i < GAME_H2_DIM; i++) {
      let s = this.b2[i];
      const off = i * GAME_H1_DIM;
      for (let j = 0; j < GAME_H1_DIM; j++) s += this.w2[off + j] * this.h1Buf[j];
      this.h2Buf[i] = s > 0 ? s : s * 0.05;
    }

    let maxLogit = -Infinity;
    let legalCount = 0;
    for (let c = 0; c < 9; c++) {
      let s = this.bPol[c];
      const off = c * GAME_H2_DIM;
      for (let j = 0; j < GAME_H2_DIM; j++) s += this.wPol[off + j] * this.h2Buf[j];
      if (board[c] !== 'empty') {
        this.polLogits[c] = -1e9;
      } else {
        this.polLogits[c] = s;
        if (s > maxLogit) maxLogit = s;
        legalCount++;
      }
    }

    if (legalCount === 0) {
      this.polProbs.fill(0);
    } else {
      let expSum = 0;
      for (let c = 0; c < 9; c++) {
        if (board[c] !== 'empty') {
          this.polProbs[c] = 0;
        } else {
          const e = Math.exp(clamp(this.polLogits[c] - maxLogit, -20, 20));
          this.polProbs[c] = e;
          expSum += e;
        }
      }
      const inv = expSum > 1e-12 ? 1 / expSum : 1 / legalCount;
      for (let c = 0; c < 9; c++) this.polProbs[c] *= inv;
    }

    let valSum = this.bVal[0];
    for (let j = 0; j < GAME_H2_DIM; j++) valSum += this.wVal[j] * this.h2Buf[j];
    const value = Math.tanh(valSum);

    return { probs: new Float32Array(this.polProbs), value };
  }

  private trainStep(
    board: readonly CellMark[],
    targetPolicy: Float32Array,
    targetValue: number,
    mischief: number,
    lr: number,
    countUpdate: boolean,
  ): void {
    const { probs, value } = this.forward(board, mischief);

    const dH2 = new Float32Array(GAME_H2_DIM);
    const dVal = (value - targetValue) * (1 - value * value);

    const freezeVal = this.frozenLayers.has('game_value');
    const freezePol = this.frozenLayers.has('game_policy');
    const freezeW2 = this.frozenLayers.has('game_w2');
    const freezeW1 = this.frozenLayers.has('game_w1');

    for (let j = 0; j < GAME_H2_DIM; j++) {
      dH2[j] += this.wVal[j] * dVal * 0.5;
      if (!freezeVal) {
        this.wVal[j] = clamp(this.wVal[j] - lr * 0.5 * dVal * this.h2Buf[j], -4, 4);
      }
    }
    if (!freezeVal) this.bVal[0] = clamp(this.bVal[0] - lr * 0.25 * dVal, -4, 4);

    for (let c = 0; c < 9; c++) {
      if (board[c] !== 'empty') continue;
      const g = probs[c] - targetPolicy[c];
      const off = c * GAME_H2_DIM;
      for (let j = 0; j < GAME_H2_DIM; j++) {
        dH2[j] += this.wPol[off + j] * g;
        if (!freezePol) {
          this.wPol[off + j] = clamp(this.wPol[off + j] - lr * g * this.h2Buf[j], -4, 4);
        }
      }
      if (!freezePol) this.bPol[c] = clamp(this.bPol[c] - lr * g * 0.5, -4, 4);
    }

    const dH1 = new Float32Array(GAME_H1_DIM);
    for (let i = 0; i < GAME_H2_DIM; i++) {
      const slope = this.h2Buf[i] > 0 ? 1 : 0.05;
      const g = dH2[i] * slope;
      if (Math.abs(g) < 1e-7) continue;
      const off = i * GAME_H1_DIM;
      for (let j = 0; j < GAME_H1_DIM; j++) {
        dH1[j] += this.w2[off + j] * g;
        if (!freezeW2) {
          this.w2[off + j] = clamp(this.w2[off + j] - lr * g * this.h1Buf[j], -4, 4);
        }
      }
      if (!freezeW2) this.b2[i] = clamp(this.b2[i] - lr * g * 0.4, -4, 4);
    }

    if (!freezeW1) {
      for (let i = 0; i < GAME_H1_DIM; i++) {
        const slope = this.h1Buf[i] > 0 ? 1 : 0.05;
        const g = dH1[i] * slope;
        if (Math.abs(g) < 1e-7) continue;
        const off = i * GAME_IN_DIM;
        for (let j = 0; j < GAME_IN_DIM; j++) {
          const inp = this.inBuf[j];
          if (inp !== 0) {
            this.w1[off + j] = clamp(this.w1[off + j] - lr * g * inp, -4, 4);
          }
        }
        this.b1[i] = clamp(this.b1[i] - lr * g * 0.4, -4, 4);
      }
    }

    if (countUpdate) this.stats.learningUpdates += 1;
  }

  /**
   * Fast offline self-play & tactical teacher bootstrap (~100ms).
   * Trains the Policy & Value network on opening, midgame, blocking, and winning boards!
   */
  public bootstrapSelfPlay(numPositions = 420): void {
    const rng = createMulberry32(202612);
    const seen = new Set<string>();
    const samples: Array<{ board: CellMark[]; target: Float32Array; val: number }> = [];

    // Generate rich diverse reachable Tic-Tac-Toe states where it's Mi's ('O') turn
    for (let ep = 0; ep < numPositions; ep++) {
      const board: CellMark[] = new Array(9).fill('empty');
      const plies = Math.floor(rng() * 4) * 2 + (rng() < 0.78 ? 1 : 0); // usually X moved first
      let turn: 'X' | 'O' = 'X';
      for (let p = 0; p < plies; p++) {
        if (checkTicTacToeWinner(board)) break;
        const empties: number[] = [];
        for (let i = 0; i < 9; i++) if (board[i] === 'empty') empties.push(i);
        if (empties.length === 0) break;
        const pick = empties[Math.floor(rng() * empties.length)];
        board[pick] = turn;
        turn = turn === 'X' ? 'O' : 'X';
      }
      if (checkTicTacToeWinner(board)) continue;
      const key = board.join(',');
      if (seen.has(key)) continue;
      seen.add(key);

      const { bestCells, value } = findOptimalMovesForO(board);
      if (bestCells.length === 0) continue;
      const target = new Float32Array(9);
      for (const c of bestCells) target[c] = 1 / bestCells.length;
      samples.push({ board: [...board], target, val: value });
    }

    for (let pass = 0; pass < 4; pass++) {
      const lr = 0.045 / (1 + pass * 0.25);
      for (const s of samples) {
        this.trainStep(s.board, s.target, s.val, 0.25, lr, false);
      }
    }

    // Initialize heatmap preview on empty board
    const preview = this.forward(new Array(9).fill('empty'), 0.25);
    this.lastPolicyHeatmap = Array.from(preview.probs);
  }

  /**
   * Chooses Mi's ('O') move completely offline using the Neural Policy + Value network.
   * Also checks for immediate 1-ply win/block tactical reflexes modulated by neural policy,
   * and evaluates the playful mischievous outside-the-grid cheat option when losing.
   */
  public chooseMove(
    board: readonly CellMark[],
    mischief = 0.25,
    allowCheat = true,
  ): GameMoveDecision {
    const { probs, value } = this.forward(board, mischief);

    // Combine pure neural policy with subtle tactical awareness so Mi plays crisp games
    const adjusted = new Float32Array(probs);
    for (let i = 0; i < 9; i++) {
      if (board[i] !== 'empty') continue;
      const testWin = [...board];
      testWin[i] = 'O';
      if (checkTicTacToeWinner(testWin) === 'O') {
        adjusted[i] += 0.65; // see immediate win!
      }
      const testBlock = [...board];
      testBlock[i] = 'X';
      if (checkTicTacToeWinner(testBlock) === 'X') {
        adjusted[i] += 0.48; // see immediate block!
      }
    }
    let sum = 0;
    for (let i = 0; i < 9; i++) sum += adjusted[i];
    if (sum > 1e-8) {
      for (let i = 0; i < 9; i++) adjusted[i] /= sum;
    }

    this.lastPolicyHeatmap = Array.from(adjusted);

    // Check if there are any legal cells left
    let bestCell = -1;
    let bestProb = -1;
    for (let i = 0; i < 9; i++) {
      if (board[i] === 'empty' && adjusted[i] > bestProb) {
        bestProb = adjusted[i];
        bestCell = i;
      }
    }

    // Mischievous outside-the-box cheat when mischief is high, value is losing, and rules not yet internalized
    const cheatChance =
      allowCheat && mischief > 0.58 && value < -0.35 && this.stats.ruleAbidingScore < 0.72
        ? clamp((mischief - 0.5) * (1 - this.stats.ruleAbidingScore) * 0.55, 0, 0.34)
        : 0;
    const cheatOutside = cheatChance > 0 && this.rng() < cheatChance;
    if (cheatOutside) {
      this.stats.cheatedCount += 1;
      return {
        cellIndex: -1,
        cheatOutside: true,
        policyProbs: Array.from(adjusted),
        predictedValue: value,
      };
    }

    return {
      cellIndex: bestCell,
      cheatOutside: false,
      policyProbs: Array.from(adjusted),
      predictedValue: value,
    };
  }

  /**
   * Online TD / Policy-Gradient learning after every completed game against the user.
   */
  public learnFromGameOutcome(
    trace: GameTraceStep[],
    winner: GameWinner,
  ): void {
    const reward = winner === 'O' ? 1.0 : winner === 'X' ? -1.0 : 0.15;
    if (winner === 'O') this.stats.wins += 1;
    else if (winner === 'X') this.stats.losses += 1;
    else if (winner === 'draw') this.stats.draws += 1;

    for (const step of trace) {
      if (step.chosenCell < 0 || step.chosenCell >= 9) continue;
      const target = new Float32Array(9);
      if (reward >= 0) {
        // Reinforce winning / drawing moves
        target[step.chosenCell] = 1;
      } else {
        // When Mi loses, consult tactical oracle for what would have saved her and learn from it!
        const { bestCells } = findOptimalMovesForO([...step.board]);
        if (bestCells.length > 0) {
          for (const c of bestCells) target[c] = 1 / bestCells.length;
        } else {
          target[step.chosenCell] = 0.2;
        }
      }
      this.trainStep(step.board, target, reward, step.mischief, 0.06, true);
    }
  }

  /** Called when the user scolds Mi for cheating outside the grid — teaches her to play fair! */
  public recordRuleScold(): void {
    this.stats.ruleAbidingScore = clamp(this.stats.ruleAbidingScore + 0.22, 0, 1);
    this.stats.learningUpdates += 1;
  }

  // --- Neural Lab Layer Hooks ---
  public pushUndo(): void {
    this.undoStack.push({
      w1: new Float32Array(this.w1),
      w2: new Float32Array(this.w2),
      wPol: new Float32Array(this.wPol),
      wVal: new Float32Array(this.wVal),
    });
    if (this.undoStack.length > 5) this.undoStack.shift();
  }

  public undo(): boolean {
    const prev = this.undoStack.pop();
    if (!prev) return false;
    this.w1.set(prev.w1);
    this.w2.set(prev.w2);
    this.wPol.set(prev.wPol);
    this.wVal.set(prev.wVal);
    return true;
  }

  public getUndoDepth(): number {
    return this.undoStack.length;
  }

  public getLayerSlice(layerId: string): Float32Array | null {
    if (layerId === 'game_w1') return this.w1;
    if (layerId === 'game_w2') return this.w2;
    if (layerId === 'game_policy') return this.wPol;
    if (layerId === 'game_value') return this.wVal;
    return null;
  }

  public serialize(): SerializedGameNet {
    return {
      version: 1,
      w1: Array.from(this.w1),
      b1: Array.from(this.b1),
      w2: Array.from(this.w2),
      b2: Array.from(this.b2),
      wPol: Array.from(this.wPol),
      bPol: Array.from(this.bPol),
      wVal: Array.from(this.wVal),
      bVal: Array.from(this.bVal),
      stats: { ...this.stats },
      lastPolicyHeatmap: [...this.lastPolicyHeatmap],
      frozenLayers: Array.from(this.frozenLayers),
    };
  }

  public deserialize(data: unknown): boolean {
    if (!data || typeof data !== 'object') return false;
    const d = data as Partial<SerializedGameNet>;
    if (
      !Array.isArray(d.w1) ||
      d.w1.length !== this.w1.length ||
      !Array.isArray(d.w2) ||
      d.w2.length !== this.w2.length ||
      !Array.isArray(d.wPol) ||
      d.wPol.length !== this.wPol.length
    ) {
      return false;
    }
    this.w1.set(d.w1);
    if (Array.isArray(d.b1) && d.b1.length === this.b1.length) this.b1.set(d.b1);
    this.w2.set(d.w2);
    if (Array.isArray(d.b2) && d.b2.length === this.b2.length) this.b2.set(d.b2);
    this.wPol.set(d.wPol);
    if (Array.isArray(d.bPol) && d.bPol.length === this.bPol.length) this.bPol.set(d.bPol);
    if (Array.isArray(d.wVal) && d.wVal.length === this.wVal.length) this.wVal.set(d.wVal);
    if (Array.isArray(d.bVal) && d.bVal.length === this.bVal.length) this.bVal.set(d.bVal);
    if (d.stats) {
      this.stats = {
        wins: Number(d.stats.wins) || 0,
        losses: Number(d.stats.losses) || 0,
        draws: Number(d.stats.draws) || 0,
        cheatedCount: Number(d.stats.cheatedCount) || 0,
        ruleAbidingScore: clamp(Number(d.stats.ruleAbidingScore ?? 0.42), 0, 1),
        learningUpdates: Number(d.stats.learningUpdates) || 0,
      };
    }
    if (Array.isArray(d.lastPolicyHeatmap) && d.lastPolicyHeatmap.length === 9) {
      this.lastPolicyHeatmap = d.lastPolicyHeatmap.map((n) => clamp(Number(n) || 0, 0, 1));
    }
    this.frozenLayers = new Set(Array.isArray(d.frozenLayers) ? d.frozenLayers : []);
    return true;
  }

  public resetToNewborn(): void {
    this.frozenLayers.clear();
    this.undoStack = [];
    this.stats = {
      wins: 0,
      losses: 0,
      draws: 0,
      cheatedCount: 0,
      ruleAbidingScore: 0.42,
      learningUpdates: 0,
    };
    this.initWeights(91337);
    this.bootstrapSelfPlay(420);
  }
}
