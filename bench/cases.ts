/**
 * The test cases of the live-model test, shared by live.ts (which calls
 * models) and presence.ts (which does not).
 *
 *   window    a stretch of a real session, starting at a request.
 *   recorded  a compaction Claude Code recorded (exported by head-to-head.js --cases).
 */
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { parseClaudeCode } from '../src/claude-code.js';
import { compact, estimateTokens } from '../src/index.js';
import type { CompactOptions } from '../src/index.js';
import { buildLedger } from '../src/ledger.js';
import type { Unit } from '../src/lines.js';
import { MARK, prepare } from '../src/render.js';
import { defaultHumanText, detectFormat, normalize } from '../src/normalize.js';
import { buildTurns } from '../src/turns.js';

export type Obj = Record<string, unknown>;
export const isObj = (v: unknown): v is Obj => typeof v === 'object' && v !== null && !Array.isArray(v);

function resultText(c: unknown): string {
  if (typeof c === 'string') return c;
  if (!Array.isArray(c)) return '';
  return c
    .map((x) => (isObj(x) ? (x.type === 'text' && typeof x.text === 'string' ? x.text : `[${String(x.type)}]`) : ''))
    .join('\n');
}

/** One message as plain text. Thinking is left out; images and files become a marker. */
export function renderMessage(m: unknown): string {
  if (!isObj(m)) return '';
  const role = m.role === 'assistant' ? 'ASSISTANT' : m.role === 'system' ? 'SYSTEM' : 'USER';
  const c = m.content;
  if (typeof c === 'string') return c.trim().length > 0 ? `${role}: ${c}` : '';
  if (!Array.isArray(c)) return '';
  const out: string[] = [];
  for (const b of c) {
    if (!isObj(b)) continue;
    if (b.type === 'text' && typeof b.text === 'string') {
      if (b.text.trim().length > 0) out.push(`${role}: ${b.text}`);
    } else if (b.type === 'tool_use') {
      out.push(`TOOL CALL ${String(b.name)}: ${JSON.stringify(b.input)}`);
    } else if (b.type === 'tool_result') {
      out.push(`TOOL RESULT${b.is_error === true ? ' (failed)' : ''}: ${resultText(b.content)}`);
    } else if (b.type === 'image' || b.type === 'document') {
      out.push(`${role}: [${b.type}]`);
    }
  }
  return out.join('\n');
}

export const render = (msgs: readonly unknown[]): string =>
  msgs
    .map(renderMessage)
    .filter((s) => s.length > 0)
    .join('\n\n');

/** The last `chars` characters of a text, starting at a line. */
export function lastChars(text: string, chars: number): string {
  if (text.length <= chars) return text;
  const cut = text.length - chars;
  const nl = text.indexOf('\n', cut);
  return nl !== -1 && nl - cut < 400 ? text.slice(nl + 1) : text.slice(cut);
}

/** For matching a quote against the original: case, spacing, quotes and escapes ignored. */
export const loose = (s: string): string =>
  s
    .toLowerCase()
    .replace(/\\[nrt]/g, ' ')
    .replace(/[\\"'`]/g, '')
    .replace(/\s+/g, ' ')
    .trim();

export interface Case {
  id: string;
  kind: 'window' | 'recorded';
  /** What foldback compacts. */
  history: unknown[];
  /** The part the questions are written from. */
  source: unknown[];
  /** Recorded cases: Claude Code's own compacted context as text, and how long it took. */
  claude?: string;
  claudeMs?: number;
  /** What the session did straight after this point: the messages that followed, when the transcript has them. */
  after?: unknown[];
}

export function jsonlFiles(dir: string, out: string[] = []): string[] {
  if (!existsSync(dir)) return out;
  for (const name of readdirSync(dir).sort()) {
    const path = join(dir, name);
    const st = statSync(path);
    if (st.isDirectory()) jsonlFiles(path, out);
    else if (name.endsWith('.jsonl') && st.size > 100_000) out.push(path);
  }
  return out;
}

interface Window {
  msgs: unknown[];
  after: unknown[];
}

/** Stretches of one session: each starts at a request, ends where no tool call is left unanswered, and fits the size. */
function windowsOf(msgs: unknown[], maxTokens: number): Window[] {
  const turns = buildTurns(normalize(msgs, 'anthropic'), 0, msgs.length, defaultHumanText);
  const starts = turns.map((t) => t.start);
  const size = msgs.map((m) => estimateTokens(renderMessage(m)));
  const endsCleanly = (e: number): boolean => {
    const m = msgs[e - 1];
    if (!isObj(m)) return false;
    if (m.role !== 'assistant') return true;
    return !(Array.isArray(m.content) && m.content.some((b) => isObj(b) && b.type === 'tool_use'));
  };
  const out: Window[] = [];
  let i = 0;
  while (i < starts.length) {
    const s = starts[i]!;
    let total = 0;
    let e = s;
    let best = -1;
    let bestTotal = 0;
    while (e < msgs.length && total + size[e]! <= maxTokens) {
      total += size[e]!;
      e++;
      if (endsCleanly(e)) {
        best = e;
        bestTotal = total;
      }
    }
    const turnsIn = starts.filter((x) => x >= s && x < best).length;
    const stop = best > s && bestTotal >= maxTokens * 0.5 && turnsIn >= 2 ? best : -1;
    if (stop !== -1) out.push({ msgs: msgs.slice(s, stop), after: msgs.slice(stop, stop + 40) });
    const from = stop !== -1 ? stop : Math.max(s + 1, e);
    while (i < starts.length && starts[i]! < from) i++;
  }
  return out;
}

export interface CaseOptions {
  /** Folder of Claude Code transcripts to cut windows from. */
  root: string;
  /** Folder of recorded compactions exported by head-to-head.js --cases. */
  recorded: string;
  windows: number;
  windowTokens: number;
  /** Questions for a recorded case are written from at most this much of the text before the compaction. */
  sourceTokens: number;
  /** Skip this many of the evenly spaced windows first: a later slice of the same spread, for a fresh set. */
  windowOffset?: number;
}

export function loadCases(o: CaseOptions): Case[] {
  const cases: Case[] = [];
  const all: Window[] = [];
  for (const file of jsonlFiles(o.root)) all.push(...windowsOf(parseClaudeCode(readFileSync(file, 'utf8')), o.windowTokens));
  // evenly spaced through everything found, so one long session does not supply them all
  const want = Math.min(o.windows, all.length);
  for (let k = 0; k < want; k++) {
    const w = all[want === 1 ? 0 : Math.round((k * (all.length - 1)) / (want - 1))]!;
    cases.push({ id: `w${k + 1}`, kind: 'window', history: w.msgs, source: w.msgs, after: w.after });
  }
  if (existsSync(o.recorded)) {
    // A session resumed from an earlier point carries a copy of the same compaction: count it once.
    const seen = new Set<string>();
    for (const name of readdirSync(o.recorded).sort()) {
      if (!name.endsWith('.json')) continue;
      const c = JSON.parse(readFileSync(join(o.recorded, name), 'utf8')) as Obj;
      const history = c.history as unknown[];
      const same = `${history.length}:${createHash('sha256').update(String(c.summary)).digest('hex')}`;
      if (seen.has(same)) continue;
      seen.add(same);
      let from = Math.max(0, Number(c.segmentStart ?? 0));
      let total = 0;
      for (let i = history.length - 1; i >= from; i--) {
        total += estimateTokens(renderMessage(history[i]));
        if (total > o.sourceTokens) {
          from = i + 1;
          break;
        }
      }
      const kept = render(Array.isArray(c.kept) ? c.kept : []);
      cases.push({
        id: `r-${name.replace(/\.json$/, '')}`,
        kind: 'recorded',
        history,
        source: history.slice(from),
        claude: String(c.summary) + (kept.length > 0 ? '\n\n' + kept : ''),
        claudeMs: Number(c.llmMs),
        after: Array.isArray(c.after) ? c.after : undefined,
      });
    }
  }
  return cases;
}

/** How many windows of this size the transcripts under `root` hold in all. */
export function countWindows(root: string, windowTokens: number): number {
  let n = 0;
  for (const file of jsonlFiles(root)) n += windowsOf(parseClaudeCode(readFileSync(file, 'utf8')), windowTokens).length;
  return n;
}

/** An answer counts as present when its words sit within this many characters of each other. */
const NEAR = 300;

const STOP = new Set(
  ('the and for was were with that this from not are has have had will would can could should but then than its into out all any you your ' +
    'our their they them been being which when what where who how why did does done use used using via per also only just after before ' +
    'because instead there here about over under more most some such each other one two new set get got make made').split(' '),
);

function wordsOf(s: string, min = 3): string[] {
  const out = new Set<string>();
  for (const t of loose(s).match(/[a-z0-9_]+/g) ?? []) if (t.length >= min && !STOP.has(t)) out.add(t);
  return [...out];
}

/** Where in `text` (already loosened) the answer is present: a position, or -1. */
export function presentAt(text: string, answer: string): number {
  const a = loose(answer).replace(/[.!]+$/, '');
  if (a.length >= 4) {
    const at = text.indexOf(a);
    if (at !== -1) return at;
  } else if (a.length > 0) {
    const m = new RegExp(`(?:^|[^a-z0-9])${a.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}(?:[^a-z0-9]|$)`).exec(text);
    return m === null ? -1 : m.index;
  }
  const toks = wordsOf(answer);
  if (toks.length === 0) return -1;
  const need = Math.max(1, Math.ceil(toks.length * 0.8));
  const occ: [number, number][] = [];
  for (let ti = 0; ti < toks.length; ti++) {
    let p = text.indexOf(toks[ti]!);
    for (let n = 0; p !== -1 && n < 500; n++) {
      occ.push([p, ti]);
      p = text.indexOf(toks[ti]!, p + 1);
    }
  }
  occ.sort((x, y) => x[0] - y[0]);
  const count = toks.map(() => 0);
  let distinct = 0;
  let lo = 0;
  for (let hi = 0; hi < occ.length; hi++) {
    if (count[occ[hi]![1]]!++ === 0) distinct++;
    while (occ[hi]![0] - occ[lo]![0] > NEAR) {
      if (--count[occ[lo]![1]]! === 0) distinct--;
      lo++;
    }
    if (distinct >= need) return occ[lo]![0];
  }
  return -1;
}

/** Every line foldback could show for a history compacted to `budget` tokens, and the messages it would keep word for word. */
export function linesOf(history: unknown[], budget: number, options: CompactOptions = {}): { units: Unit[]; kept: unknown[] } {
  const r = compact(history, { ...options, budget, force: true });
  const msgs = normalize(history, detectFormat(history));
  let head = 0;
  while (head < msgs.length && msgs[head]!.role === 'system') head++;
  const cut = msgs.length - r.stats.tailMessages;
  const turns = buildTurns(msgs, head, cut, (t) => (t.startsWith(MARK) ? '' : defaultHumanText(t)));
  const prep = prepare(turns, buildLedger(turns, /todo|plan|checklist/i));
  return { units: prep.lines.units, kept: r.messages.slice(1) };
}

/**
 * What the session did next, when the transcript shows it: the message that
 * came in (typed by the person, or put in by the harness; '' when the
 * assistant simply carried on) and the assistant's first moves after it.
 */
export function nextStep(c: Case): { user: string; real: string } | undefined {
  if (c.after === undefined || c.after.length < 2) return undefined;
  const msgs = normalize(c.after, 'anthropic');
  const incoming: string[] = [];
  let from = 0;
  while (from < msgs.length && msgs[from]!.role === 'user' && !msgs[from]!.blocks.some((b) => b.kind === 'result')) {
    for (const b of msgs[from]!.blocks) if (b.kind === 'text' && b.text.trim().length > 0) incoming.push(b.text.trim());
    from++;
  }
  if (from >= msgs.length || msgs[from]!.role !== 'assistant') return undefined;
  // the assistant's moves up to the next thing the person typed
  const typed = (i: number): boolean => {
    const m = msgs[i]!;
    if (m.role !== 'user' || m.blocks.some((b) => b.kind === 'result')) return false;
    return defaultHumanText(m.blocks.filter((b) => b.kind === 'text').map((b) => b.text).join('\n')).trim().length > 0;
  };
  let to = from;
  while (to < msgs.length && to < from + 8 && !typed(to)) to++;
  const real = render(c.after.slice(from, to)).slice(0, 2500);
  if (real.trim().length < 20) return undefined;
  return { user: incoming.join('\n\n').slice(0, 4000), real };
}
