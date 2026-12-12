/**
 * A check that needs no model and no key: for the questions an earlier live
 * run wrote (bench/results/live.json), is each reference answer present in
 * foldback's output at the size the LLM's version had?
 *
 * "Present" means the answer is there word for word, or at least four fifths
 * of its words sit within 300 characters of each other. The live run's own
 * marks show how well that predicts a right answer (printed first), so this
 * is a development aid: it is quick and free, and it is not the verdict.
 *
 *   node .build/bench/presence.js [--live FILE] [--root DIR] [--recorded DIR]
 *     [--reader NAME] [--dump N] [--only lost|absent] [--case ID] [--show ID]
 */
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { compact, estimateTokens } from '../src/index.js';
import type { CompactOptions } from '../src/index.js';
import { FILL } from '../src/select.js';
import { BRIEF, rebrief } from '../src/brief.js';
import type { Archive } from '../src/index.js';
import { FEATURES } from '../src/lines.js';
import { lineWeights } from '../src/weights.js';
import { defaultHumanText, normalize } from '../src/normalize.js';
import { buildTurns } from '../src/turns.js';

import { linesOf, loadCases, loose, presentAt, render } from './cases.js';
import type { Case, Obj } from './cases.js';

const args = process.argv.slice(2);
const arg = (name: string): string | undefined => {
  const i = args.indexOf(`--${name}`);
  return i !== -1 ? args[i + 1] : undefined;
};
const LIVE = arg('live') ?? join('bench', 'results', 'live.json');
const ROOT = arg('root') ?? join('bench', 'data', 'public');
const RECORDED = arg('recorded') ?? join('bench', 'data', 'cases');
const DUMP = Number(arg('dump') ?? 0);
const ONLY = arg('only') ?? 'lost';
const CASE = arg('case');
const SHOW = arg('show');
const READER = arg('reader');
/** Try other settings without rebuilding: --line-weights FILE (as fit.js writes it), --fill JSON, --weights JSON, --tail-share X. */
const TRY: CompactOptions = {};
if (arg('line-weights') !== undefined) TRY.lineWeights = lineWeights(JSON.parse(readFileSync(arg('line-weights')!, 'utf8')));
if (arg('fill') !== undefined) Object.assign(FILL, JSON.parse(arg('fill')!) as Record<string, number>);
if (arg('weights') !== undefined) TRY.weights = JSON.parse(arg('weights')!) as CompactOptions['weights'];
if (arg('tail-share') !== undefined) TRY.tailShare = Number(arg('tail-share'));
if (arg('tail-block') !== undefined) TRY.tailBlockChars = Number(arg('tail-block'));
/** --ceiling: how many answers are among the lines foldback could show at all, and which kind of line holds the ones it left out. */
const CEILING = args.includes('--ceiling');
/** --brief SHARE: give this share of the size to a brief written for each question, and the rest to the digest. */
const BRIEF_SHARE = Number(arg('brief') ?? 0);
/** --brief-only TOKENS: measure the brief by itself, with nothing else in front of the reader. */
const BRIEF_ONLY = Number(arg('brief-only') ?? 0);
if (arg('brief-set') !== undefined) Object.assign(BRIEF, JSON.parse(arg('brief-set')!) as Record<string, number>);
interface LiveCase {
  id: string;
  kind: 'window' | 'recorded';
  sourceTokens: number;
  questions: { q: string; a: string; category: string; pos: number }[];
  arms: Record<string, Record<string, { grades: boolean[]; error?: string }>>;
  texts: Record<string, { llm: string; foldback: string }>;
}

if (!existsSync(LIVE)) {
  console.error(`${LIVE} not found: this check reuses the questions of an earlier live run.`);
  process.exit(1);
}
const live = JSON.parse(readFileSync(LIVE, 'utf8')) as { settings: Obj; cases: LiveCase[] };
const cases = new Map<string, Case>();
for (const c of loadCases({
  root: ROOT,
  recorded: RECORDED,
  windows: Number(live.settings.windows ?? 8),
  windowTokens: Number(live.settings.windowTokens ?? 50_000),
  sourceTokens: 160_000,
})) {
  cases.set(c.id, c);
}

/** foldback's output for a case at no more text than the LLM's version had: the same rule as the live run. */
function foldTo(c: Case, llmChars: number, llmTokens: number): { text: string; digest: string; messages: unknown[]; archive: Archive } {
  let budget = llmTokens;
  let folded = compact(c.history, { ...TRY, budget });
  let text = render(folded.messages);
  for (let round = 0; round < 8 && text.length > llmChars; round++) {
    budget = Math.floor(budget * 0.96);
    folded = compact(c.history, { ...TRY, budget });
    text = render(folded.messages);
  }
  return { text, digest: folded.digest, messages: folded.messages, archive: folded.archive };
}

/** Where the answer was stated in the original: who said it. */
function sourceOf(c: Case, answer: string): { label: string; snippet: string } {
  const msgs = normalize(c.source, 'anthropic');
  const turns = buildTurns(msgs, 0, msgs.length, defaultHumanText);
  const found: Record<string, string> = {};
  const look = (kind: string, text: string): void => {
    if (found[kind] !== undefined || text.length === 0) return;
    const l = loose(text);
    const at = presentAt(l, answer);
    if (at !== -1) found[kind] = l.slice(Math.max(0, at - 120), at + 260);
  };
  for (const t of turns) {
    for (const a of t.asks) look('user', a.text);
    for (const n of t.notes) look('note', n.text);
    for (const n of t.answer) look(t.unfinished ? 'note' : 'reply', n.text);
    for (const call of t.calls) {
      look('call', call.text);
      look('result', call.rText);
    }
  }
  for (const kind of ['reply', 'note', 'user', 'call', 'result']) {
    if (found[kind] !== undefined) return { label: kind, snippet: found[kind]! };
  }
  return { label: 'none', snippet: '' };
}

const pct = (a: number, b: number): string => (b === 0 ? '  n/a' : `${((100 * a) / b).toFixed(0).padStart(3)}%`);

interface Row {
  c: LiveCase;
  reader: string;
  i: number;
  llmHas: boolean;
  oldHas: boolean;
  newHas: boolean;
  llmRight: boolean;
  oldRight: boolean;
}

/** Every line foldback could show for a case (as loosened text), plus the kind of each. */
function candidates(c: Case, budget: number): { all: string; units: { group: string; text: string; x: number[]; len: number }[] } {
  const l = linesOf(c.history, budget, TRY);
  const units = l.units.map((u) => ({ group: u.head ? 'head' : u.group, text: loose(u.text), x: u.x, len: u.text.length }));
  return { all: units.map((u) => u.text).join('\n') + '\n' + loose(render(l.kept)), units };
}
/** group -> [lines, lines holding an answer, feature sums over all lines, feature sums over answer lines, length sums] */
const lift: Record<string, { n: number; hit: number; all: number[]; ans: number[]; lenAll: number; lenAns: number }> = {};
const ceiling: Record<string, { n: number; source: number; cand: number; now: number; missed: Record<string, number>; unpicked: Record<string, number> }> = {};

const rows: Row[] = [];
const texts = new Map<string, string>();
let mismatched = 0;
for (const lc of live.cases) {
  const c = cases.get(lc.id);
  if (c === undefined || lc.questions.length === 0 || (CASE !== undefined && lc.id !== CASE)) continue;
  if (estimateTokens(render(c.source)) !== lc.sourceTokens) mismatched++;
  for (const reader of Object.keys(lc.texts)) {
    if (READER !== undefined && reader !== READER) continue;
    const t = lc.texts[reader]!;
    const now = foldTo(c, Math.floor(t.llm.length * (1 - BRIEF_SHARE)), Math.floor(estimateTokens(t.llm) * (1 - BRIEF_SHARE)));
    const briefTokens = Math.floor(estimateTokens(t.llm) * BRIEF_SHARE);
    const visible = BRIEF_SHARE > 0 ? now.text : '';
    texts.set(`${lc.id}:${reader}`, now.text);
    const llmL = loose(t.llm);
    const oldL = loose(t.foldback);
    const newL = loose(now.text);
    const arms = lc.arms[reader] ?? {};
    if (CEILING && reader === Object.keys(lc.texts)[0]) {
      const cand = candidates(c, estimateTokens(t.llm));
      const srcL = loose(render(c.source));
      const row = (ceiling[lc.kind] ??= { n: 0, source: 0, cand: 0, now: 0, missed: {}, unpicked: {} });
      const holds = new Set<number>();
      for (const q of lc.questions) {
        const at = cand.units.findIndex((x) => presentAt(x.text, q.a) !== -1);
        if (at !== -1) holds.add(at);
      }
      cand.units.forEach((u, ui) => {
        const g = (lift[u.group === 'head' ? 'ask' : u.group] ??= { n: 0, hit: 0, all: FEATURES.map(() => 0), ans: FEATURES.map(() => 0), lenAll: 0, lenAns: 0 });
        g.n++;
        g.lenAll += u.len;
        u.x.forEach((v, k) => (g.all[k] += v));
        if (holds.has(ui)) {
          g.hit++;
          g.lenAns += u.len;
          u.x.forEach((v, k) => (g.ans[k] += v));
        }
      });
      for (const q of lc.questions) {
        row.n++;
        const inSource = presentAt(srcL, q.a) !== -1;
        const inCand = presentAt(cand.all, q.a) !== -1;
        const inNow = presentAt(newL, q.a) !== -1;
        if (inSource) row.source++;
        if (inCand) row.cand++;
        if (inNow) row.now++;
        if (inSource && !inCand) {
          const label = sourceOf(c, q.a).label;
          row.missed[label] = (row.missed[label] ?? 0) + 1;
        } else if (inCand && !inNow) {
          const u = cand.units.find((x) => presentAt(x.text, q.a) !== -1);
          const label = u === undefined ? 'spread over lines' : u.group;
          row.unpicked[label] = (row.unpicked[label] ?? 0) + 1;
        }
      }
    }
    lc.questions.forEach((q, i) => {
      rows.push({
        c: lc,
        reader,
        i,
        llmHas: presentAt(llmL, q.a) !== -1,
        oldHas: presentAt(oldL, q.a) !== -1,
        newHas:
          BRIEF_ONLY > 0
            ? presentAt(loose(rebrief(now.archive, q.q, { maxTokens: BRIEF_ONLY })), q.a) !== -1
            : presentAt(BRIEF_SHARE > 0 ? newL + '\n' + loose(rebrief(now.archive, q.q, { maxTokens: briefTokens, visible })) : newL, q.a) !== -1,
        llmRight: arms.llm?.grades[i] === true,
        oldRight: arms.foldback?.grades[i] === true,
      });
    });
  }
}
if (mismatched > 0) console.log(`warning: ${mismatched} cases no longer match the live run's source text`);

const readers = [...new Set(rows.map((r) => r.reader))];

console.log('How well "the answer is present" predicted a right answer in the live run:');
const rate: Record<string, { has: number; hasNot: number }> = {};
for (const reader of readers) {
  for (const arm of ['llm', 'old'] as const) {
    const rs = rows.filter((r) => r.reader === reader);
    const has = rs.filter((r) => (arm === 'llm' ? r.llmHas : r.oldHas));
    const not = rs.filter((r) => !(arm === 'llm' ? r.llmHas : r.oldHas));
    const right = (xs: Row[]): number => xs.filter((r) => (arm === 'llm' ? r.llmRight : r.oldRight)).length;
    rate[`${reader}:${arm}`] = { has: right(has) / Math.max(1, has.length), hasNot: right(not) / Math.max(1, not.length) };
    console.log(
      `  ${reader.padEnd(9)} ${(arm === 'llm' ? 'LLM summary' : 'foldback, as it was').padEnd(20)} present ${pct(right(has), has.length)} right (${has.length})   absent ${pct(right(not), not.length)} right (${not.length})`,
    );
  }
}

for (const kind of ['window', 'recorded'] as const) {
  for (const reader of readers) {
    const rs = rows.filter((r) => r.c.kind === kind && r.reader === reader);
    if (rs.length === 0) continue;
    const n = rs.length;
    const k = rate[`${reader}:old`]!;
    const expect = (has: (r: Row) => boolean): number => rs.reduce((a, r) => a + (has(r) ? k.has : k.hasNot), 0);
    console.log(`\n=== ${kind}, at ${reader}'s size (${n} questions) ===`);
    console.log(`  answer present:  LLM summary ${pct(rs.filter((r) => r.llmHas).length, n)}   foldback as it was ${pct(rs.filter((r) => r.oldHas).length, n)}   foldback now ${pct(rs.filter((r) => r.newHas).length, n)}`);
    console.log(
      `  marked right in the live run:  LLM summary ${pct(rs.filter((r) => r.llmRight).length, n)}   foldback as it was ${pct(rs.filter((r) => r.oldRight).length, n)}` +
        `   foldback now, expected from presence ${pct(expect((r) => r.newHas), n)} (as it was, by the same sum: ${pct(expect((r) => r.oldHas), n)})`,
    );
    const cats = ['request', 'file', 'command', 'error', 'decision', 'state'];
    console.log(
      '  present by category (LLM / was / now): ' +
        cats
          .map((cat) => {
            const xs = rs.filter((r) => r.c.questions[r.i]!.category.toLowerCase().trim() === cat);
            return `${cat} ${pct(xs.filter((r) => r.llmHas).length, xs.length).trim()}/${pct(xs.filter((r) => r.oldHas).length, xs.length).trim()}/${pct(xs.filter((r) => r.newHas).length, xs.length).trim()} (${xs.length})`;
          })
          .join('  '),
    );
    const parts = ['early', 'middle', 'late'];
    console.log(
      '  present by position (LLM / was / now): ' +
        parts
          .map((name, pi) => {
            const xs = rs.filter((r) => {
              const p = r.c.questions[r.i]!.pos;
              return (p < 1 / 3 ? 0 : p < 2 / 3 ? 1 : 2) === pi;
            });
            return `${name} ${pct(xs.filter((r) => r.llmHas).length, xs.length).trim()}/${pct(xs.filter((r) => r.oldHas).length, xs.length).trim()}/${pct(xs.filter((r) => r.newHas).length, xs.length).trim()} (${xs.length})`;
          })
          .join('  '),
    );
    console.log('  per case (LLM / was / now): ' + [...new Set(rs.map((r) => r.c.id))].map((id) => {
      const xs = rs.filter((r) => r.c.id === id);
      return `${id} ${xs.filter((r) => r.llmHas).length}/${xs.filter((r) => r.oldHas).length}/${xs.filter((r) => r.newHas).length} of ${xs.length}`;
    }).join('  '));
  }
}

if (DUMP > 0) {
  const reader = READER ?? readers[0]!;
  const pick = rows.filter(
    (r) =>
      r.reader === reader &&
      (CASE === undefined || r.c.id === CASE) &&
      (ONLY === 'absent' ? !r.newHas : ONLY === 'lost' ? r.llmHas && !r.newHas : true),
  );
  console.log(`\n--- ${Math.min(DUMP, pick.length)} of ${pick.length} questions (${ONLY}, ${reader}) ---`);
  const by: Record<string, number> = {};
  for (const r of pick) {
    const src = sourceOf(cases.get(r.c.id)!, r.c.questions[r.i]!.a);
    by[src.label] = (by[src.label] ?? 0) + 1;
  }
  console.log('stated in: ' + Object.entries(by).map(([k, v]) => `${k} ${v}`).join(', '));
  for (const r of pick.slice(0, DUMP)) {
    const q = r.c.questions[r.i]!;
    const src = sourceOf(cases.get(r.c.id)!, q.a);
    console.log(`\n[${r.c.id} ${q.category} pos ${q.pos.toFixed(2)}] ${q.q}\n  A: ${q.a}\n  stated in ${src.label}: …${src.snippet}…`);
  }
}

if (SHOW !== undefined) {
  const reader = READER ?? readers[0]!;
  console.log(`\n--- foldback now, ${SHOW} at ${reader}'s size ---\n${texts.get(`${SHOW}:${reader}`) ?? '(no such case)'}`);
}
if (CEILING) {
  for (const kind of Object.keys(ceiling)) {
    const r = ceiling[kind]!;
    console.log(`\n=== ceiling, ${kind} (${r.n} questions) ===`);
    console.log(`  answer in the original ${r.source}, among the lines foldback could show ${r.cand}, in the digest it built ${r.now}`);
    console.log(`  in the original but not a line: ${JSON.stringify(r.missed)}`);
    console.log(`  a line, but not picked: ${JSON.stringify(r.unpicked)}`);
  }
}
if (CEILING) {
  console.log('\n=== what marks a line that holds an answer (mean of each measurement: answer lines / all lines) ===');
  for (const g of Object.keys(lift)) {
    const r = lift[g]!;
    const parts: string[] = [];
    FEATURES.forEach((f, k) => {
      const a = r.ans[k]! / Math.max(1, r.hit);
      const b = r.all[k]! / Math.max(1, r.n);
      if (f !== 'bias' && (a > 0.02 || b > 0.02)) parts.push(`${f} ${a.toFixed(2)}/${b.toFixed(2)}`);
    });
    console.log(`${g}: ${r.hit} of ${r.n} lines hold an answer; mean length ${(r.lenAns / Math.max(1, r.hit)).toFixed(0)}/${(r.lenAll / Math.max(1, r.n)).toFixed(0)}\n   ${parts.join('  ')}`);
  }
}
