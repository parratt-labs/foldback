/**
 * Fit the line weights of src/weights.ts on recorded compactions.
 *
 * For every line foldback could show, the label is whether the summary a
 * model wrote of the same conversation reflects it: most of the line's words
 * turn up close together in the summary. A logistic regression per kind of
 * line then learns which measurements of a line predict that. Only the fitted
 * numbers leave this script, never any text.
 *
 *   node .build/bench/fit.js --cases DIR [--valid DIR] [--l2 2] [--out FILE] [--label reflect|facts|both]
 *
 * DIR holds cases written by head-to-head.js --cases. The shipped weights came
 * from the tuning set only, with the default label:
 *
 *   node .build/bench/head-to-head.js --quiet --cases DIR --cases-split dev
 *   node .build/bench/fit.js --cases DIR --out weights.json
 */
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { estimateTokens } from '../src/index.js';
import { FEATURES, GROUPS, wordsOf } from '../src/lines.js';
import type { Group } from '../src/lines.js';
import { lineWeights } from '../src/weights.js';
import { linesOf, loadCases, loose, presentAt, render } from './cases.js';

const args = process.argv.slice(2);
const arg = (name: string): string | undefined => {
  const i = args.indexOf(`--${name}`);
  return i !== -1 ? args[i + 1] : undefined;
};
const CASES = arg('cases');
const VALID = arg('valid');
const L2 = Number(arg('l2') ?? 2);
const OUT = arg('out');
const NEAR = Number(arg('near') ?? 400);
const HI = Number(arg('hi') ?? 0.75);
const LO = Number(arg('lo') ?? 0.45);
/** Which label: 'reflect' (the line's words sit close together in the summary), 'facts' (the line is where a rare word of the summary comes from), 'both'. */
const LABEL = arg('label') ?? 'reflect';
/** A word counts as rare when at most this many lines of the conversation hold it. */
const RARE = Number(arg('rare') ?? 6);
/**
 * --qa FILE: learn instead from the questions of a live run (bench/results/live.json): the label is whether a line holds
 * the answer to one of them. --base FILE starts from weights fitted the other way and learns only the difference.
 * --holdout ID,ID leaves cases out, to check the result on cases it never saw.
 */
const QA = arg('qa');
const BASE = arg('base') !== undefined ? lineWeights(JSON.parse(readFileSync(arg('base')!, 'utf8'))) : undefined;
const HOLDOUT = new Set((arg('holdout') ?? '').split(',').filter((x) => x.length > 0));
if (CASES === undefined && QA === undefined) {
  console.error('usage: fit.js --cases DIR [--valid DIR] [--l2 2] [--out FILE]   or   fit.js --qa LIVE.json [--base FILE] [--holdout ID]');
  process.exit(1);
}

interface Rows {
  x: number[][];
  y: number[];
  /** A starting score per line, which the fit then corrects. */
  o?: number[];
}
type Data = Record<Group, Rows>;
const empty = (): Data => ({ ask: { x: [], y: [] }, reply: { x: [], y: [] }, note: { x: [], y: [] }, call: { x: [], y: [] } });

const WORD = /[a-z0-9_]{3,}/g;
function indexWords(text: string): Map<string, number[]> {
  const idx = new Map<string, number[]>();
  const lower = text.toLowerCase();
  WORD.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = WORD.exec(lower)) !== null) {
    const list = idx.get(m[0]);
    if (list === undefined) idx.set(m[0], [m.index]);
    else if (list.length < 400) list.push(m.index);
  }
  return idx;
}

/** The largest share of a line's words (rarer-looking ones count double) found within NEAR characters of each other in the summary. */
function reflected(idx: Map<string, number[]>, words: readonly string[]): number {
  const wts = words.map((w) => (/\d|_/.test(w) || w.length >= 10 ? 2 : 1));
  let total = 0;
  const ev: [number, number][] = [];
  for (let k = 0; k < words.length; k++) {
    total += wts[k]!;
    const ps = idx.get(words[k]!);
    if (ps !== undefined) for (const p of ps) ev.push([p, k]);
  }
  if (ev.length === 0) return 0;
  ev.sort((a, b) => a[0] - b[0]);
  const cnt = new Int32Array(words.length);
  let have = 0;
  let best = 0;
  let lo = 0;
  for (let hi = 0; hi < ev.length; hi++) {
    const k = ev[hi]![1];
    if (cnt[k]!++ === 0) have += wts[k]!;
    while (ev[hi]![0] - ev[lo]![0] > NEAR) {
      const j = ev[lo]![1];
      if (--cnt[j]! === 0) have -= wts[j]!;
      lo++;
    }
    if (have > best) best = have;
  }
  return best / total;
}

function load(dir: string): { data: Data; cases: number; lines: number } {
  const data = empty();
  let cases = 0;
  let lines = 0;
  for (const name of readdirSync(dir).sort()) {
    if (!name.endsWith('.json')) continue;
    const c = JSON.parse(readFileSync(join(dir, name), 'utf8')) as { history: unknown[]; summary: string; kept: unknown[] };
    if (typeof c.summary !== 'string' || c.summary.length < 200) continue;
    const budget = Math.ceil(c.summary.length / 4) + Math.ceil(render(c.kept ?? []).length / 4);
    const idx = indexWords(c.summary);
    const flat = c.summary.toLowerCase().replace(/\s+/g, ' ');
    const units = linesOf(c.history, budget).units;
    const wordsAll = units.map((u) => wordsOf(u.text));
    // how many lines hold each word
    const df = new Map<string, number>();
    for (const ws of wordsAll) for (const w of ws) df.set(w, (df.get(w) ?? 0) + 1);
    for (let ui = 0; ui < units.length; ui++) {
      const u = units[ui]!;
      const words = wordsAll[ui]!;
      let y = 0;
      if (LABEL !== 'facts') {
        if (words.length < 3) y = u.text.length >= 8 && flat.indexOf(u.text.toLowerCase().replace(/\s+/g, ' ')) !== -1 ? 1 : 0;
        else {
          const f = reflected(idx, words);
          y = f >= HI ? 1 : f <= LO ? 0 : (f - LO) / (HI - LO);
        }
      }
      if (LABEL !== 'reflect') {
        // credit for each rare word of this line that the summary also uses, shared among the lines that hold it
        let credit = 0;
        for (const w of words) {
          const n = df.get(w)!;
          if (n > RARE || w.length < 4 || !idx.has(w)) continue;
          credit += (/\d|_/.test(w) ? 1 : 0.5) / n;
        }
        y = Math.max(y, Math.min(1, credit));
      }
      data[u.group].x.push(u.x);
      data[u.group].y.push(y);
      lines++;
    }
    cases++;
  }
  return { data, cases, lines };
}

function loadQa(file: string): { data: Data; cases: number; lines: number } {
  const live = JSON.parse(readFileSync(file, 'utf8')) as {
    settings: Record<string, unknown>;
    cases: { id: string; questions: { a: string }[]; texts: Record<string, { llm: string }> }[];
  };
  const all = loadCases({
    root: join('bench', 'data', 'public'),
    recorded: join('bench', 'data', 'cases'),
    windows: Number(live.settings.windows ?? 8),
    windowTokens: Number(live.settings.windowTokens ?? 50_000),
    sourceTokens: 160_000,
  });
  const data = empty();
  for (const g of GROUPS) data[g].o = [];
  let cases = 0;
  let lines = 0;
  for (const lc of live.cases) {
    const c = all.find((x) => x.id === lc.id);
    const reader = Object.keys(lc.texts)[0];
    if (c === undefined || reader === undefined || HOLDOUT.has(lc.id) || lc.questions.length === 0) continue;
    for (const u of linesOf(c.history, estimateTokens(lc.texts[reader]!.llm)).units) {
      const t = loose(u.text);
      const rows = data[u.group];
      rows.x.push(u.x);
      rows.y.push(lc.questions.some((q) => presentAt(t, q.a) !== -1) ? 1 : 0);
      let z = 0;
      if (BASE !== undefined) for (let k = 0; k < u.x.length; k++) z += BASE[u.group][k]! * u.x[k]!;
      rows.o!.push(z);
      lines++;
    }
    cases++;
  }
  return { data, cases, lines };
}

const sigmoid = (z: number): number => 1 / (1 + Math.exp(-z));

/** Logistic regression by Newton's method, with a ridge penalty on everything but the bias. */
function fit(rows: Rows, l2: number): number[] {
  const d = FEATURES.length;
  const w = new Array<number>(d).fill(0);
  const n = rows.x.length;
  if (n === 0) return w;
  for (let iter = 0; iter < 30; iter++) {
    const g = new Float64Array(d);
    const H = Array.from({ length: d }, () => new Float64Array(d));
    for (let i = 0; i < n; i++) {
      const x = rows.x[i]!;
      let z = rows.o !== undefined ? rows.o[i]! : 0;
      for (let k = 0; k < d; k++) z += w[k]! * x[k]!;
      const p = sigmoid(z);
      const e = p - rows.y[i]!;
      const s = Math.max(1e-6, p * (1 - p));
      for (let k = 0; k < d; k++) {
        const xk = x[k]!;
        if (xk === 0) continue;
        g[k] += e * xk;
        const row = H[k]!;
        for (let j = 0; j <= k; j++) row[j] += s * xk * x[j]!;
      }
    }
    for (let k = 0; k < d; k++) {
      for (let j = 0; j < k; j++) H[j]![k] = H[k]![j]!;
      const pen = k === 0 ? 1e-6 : l2;
      g[k] += pen * w[k]!;
      H[k]![k] += pen;
    }
    // solve H * step = g
    const a = H.map((row, k) => [...row, g[k]!]);
    for (let c = 0; c < d; c++) {
      let piv = c;
      for (let r = c + 1; r < d; r++) if (Math.abs(a[r]![c]!) > Math.abs(a[piv]![c]!)) piv = r;
      [a[c], a[piv]] = [a[piv]!, a[c]!];
      const div = a[c]![c]!;
      for (let j = c; j <= d; j++) a[c]![j] /= div;
      for (let r = 0; r < d; r++) {
        if (r === c) continue;
        const f = a[r]![c]!;
        if (f === 0) continue;
        for (let j = c; j <= d; j++) a[r]![j] -= f * a[c]![j]!;
      }
    }
    let moved = 0;
    for (let k = 0; k < d; k++) {
      const step = Math.max(-4, Math.min(4, a[k]![d]!));
      w[k] -= step;
      moved = Math.max(moved, Math.abs(step));
    }
    if (moved < 1e-4) break;
  }
  return w;
}

/** [share of lines the summary reflects, how well the score ranks them (0.5 is chance, 1 is perfect)] */
function quality(rows: Rows, w: readonly number[]): [number, number] {
  const n = rows.x.length;
  if (n === 0) return [0, 0.5];
  const scored: [number, number][] = [];
  let pos = 0;
  for (let i = 0; i < n; i++) {
    let z = rows.o !== undefined ? rows.o[i]! : 0;
    for (let k = 0; k < w.length; k++) z += w[k]! * rows.x[i]![k]!;
    scored.push([z, rows.y[i]!]);
    pos += rows.y[i]!;
  }
  scored.sort((a, b) => a[0] - b[0]);
  // ranking quality with soft labels: each line counts as y of a kept line and 1 - y of a dropped one
  let neg = 0;
  let wins = 0;
  for (const [, y] of scored) {
    wins += y * neg;
    neg += 1 - y;
  }
  return [pos / n, neg > 0 && pos > 0 ? wins / (pos * neg) : 0.5];
}

const train = QA !== undefined ? loadQa(QA) : load(CASES!);
console.log(`${train.cases} compactions, ${train.lines} lines`);
const named: Record<string, Record<string, number>> = {};
const fitted = {} as Record<Group, number[]>;
for (const g of GROUPS) {
  const w = fit(train.data[g], L2);
  fitted[g] = w;
  const [rate, auc] = quality(train.data[g], w);
  console.log(`${g.padEnd(6)} ${String(train.data[g].x.length).padStart(7)} lines, ${(rate * 100).toFixed(1)}% reflected in the summary, ranking ${auc.toFixed(3)}`);
  const o: Record<string, number> = {};
  FEATURES.forEach((f, k) => {
    const v = Math.round((w[k]! + (QA !== undefined && BASE !== undefined ? BASE[g][k]! : 0)) * 100) / 100;
    if (v !== 0) o[f] = v;
  });
  named[g] = o;
}
if (VALID !== undefined) {
  const valid = load(VALID);
  console.log(`\nheld back from the fit: ${valid.cases} compactions, ${valid.lines} lines`);
  for (const g of GROUPS) {
    const [rate, auc] = quality(valid.data[g], fitted[g]);
    console.log(`${g.padEnd(6)} ${String(valid.data[g].x.length).padStart(7)} lines, ${(rate * 100).toFixed(1)}% reflected, ranking ${auc.toFixed(3)}`);
  }
}
const text = JSON.stringify(named);
if (OUT !== undefined) writeFileSync(OUT, text + '\n');
else console.log('\n' + text);
