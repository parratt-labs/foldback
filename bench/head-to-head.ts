/**
 * Head-to-head against real LLM compaction, with no model calls.
 *
 * Claude Code writes every session to a .jsonl transcript. When it compacts a
 * session it records how long the LLM took, the summary the LLM wrote, and
 * the messages it kept. The transcript also holds everything that happened
 * next. So each recorded compaction is a ready-made test case:
 *
 *   1. Take the conversation exactly as it stood at the compaction.
 *   2. Compact it with foldback, at the same size the LLM's result had.
 *   3. Look at what the session went on to use afterwards (file paths, code
 *      names, web addresses the assistant wrote after the compaction that came
 *      from before it and that nothing after it had shown again).
 *   4. Count how many of those each compacted context still contained.
 *
 * A second measure asks the reverse question: of the specifics the LLM chose
 * to put in its summary (names, numbers and terms that are particular to that
 * conversation), how many does foldback's output also contain?
 *
 * Usage: node .build/bench/head-to-head.js [--root DIR] [--limit N] [--split dev|test|all] [--out FILE]
 *
 *   --root DIR       folder of Claude Code transcripts (default ~/.claude/projects)
 *   --split          dev = the 30% of conversations the defaults were tuned on, test = the rest
 *   --out FILE       write the aggregate numbers as JSON
 *   --sources        also report where in the history the kept and the lost things live
 *   --sweep FILE     compare several settings in one pass (a JSON list of { name, tune?, options? })
 *   --tail-share X, --tail-block N, --weights JSON, --tune JSON   override one setting
 *   --dump DIR       write each digest next to the LLM's summary, to read side by side
 *   --cases DIR      write each case as JSON (history, the LLM's summary, the messages it kept), for bench/live.ts
 *   --cases-split    dev | test: with --cases, write only that set's cases (bench/fit.ts is run on dev)
 *
 * Only aggregate numbers are printed or written, with two exceptions: --dump
 * and --cases write conversation text to the folder you name. Nothing is sent anywhere.
 */
import { createHash } from 'node:crypto';
import { createReadStream, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';
import { performance } from 'node:perf_hooks';
import { createInterface } from 'node:readline';
import { anchorKeys } from '../src/anchors.js';
import { fromClaudeCode } from '../src/claude-code.js';
import { compact } from '../src/index.js';
import type { CompactOptions, SectionWeights } from '../src/index.js';
import { defaultHumanText, normalize, textOf } from '../src/normalize.js';
import { buildTurns } from '../src/turns.js';
import { buildLedger } from '../src/ledger.js';
import { TUNE } from '../src/render.js';
import { basename as baseOf } from '../src/anchors.js';

type Obj = Record<string, unknown>;
const isObj = (v: unknown): v is Obj => typeof v === 'object' && v !== null && !Array.isArray(v);

// ---------- arguments ----------
const args = process.argv.slice(2);
const arg = (name: string): string | undefined => {
  const i = args.indexOf(`--${name}`);
  return i !== -1 ? args[i + 1] : undefined;
};
const ROOT = arg('root') ?? join(homedir(), '.claude', 'projects');
const LIMIT = arg('limit') !== undefined ? Number(arg('limit')) : Infinity;
const SPLIT = arg('split') ?? 'all';
const OUT = arg('out');
const TAIL_SHARE = arg('tail-share') !== undefined ? Number(arg('tail-share')) : undefined;
const TAIL_BLOCK = arg('tail-block') !== undefined ? Number(arg('tail-block')) : undefined;
const WEIGHTS = arg('weights') !== undefined ? (JSON.parse(arg('weights')!) as Partial<SectionWeights>) : undefined;
const QUIET = args.includes('--quiet');
/** Override the library's internal constants, e.g. --tune '{"answerHalfLife":6}'. For tuning runs only. */
if (arg('tune') !== undefined) Object.assign(TUNE, JSON.parse(arg('tune')!) as Record<string, number>);
/**
 * Compare several settings in one pass: --sweep FILE, a JSON list of
 * { name, tune?, options? }. Each is run on every compaction next to the default.
 */
interface SweepConfig {
  name: string;
  tune?: Record<string, number>;
  options?: CompactOptions;
}
const SWEEP: SweepConfig[] | undefined =
  arg('sweep') !== undefined ? (JSON.parse(readFileSync(arg('sweep')!, 'utf8')) as SweepConfig[]) : undefined;
const TUNE_BASE = { ...TUNE };
interface SweepCase {
  chain: number;
  cats: Record<string, [number, number]>;
  hit: Set<string>;
  sum: Set<string>;
  ms: number;
}
const sweepCases: SweepCase[][] = (SWEEP ?? []).map(() => []);
/** Write each digest next to the LLM's summary for reading side by side. The files hold transcript text: keep them private. */
const DUMP = arg('dump');
/** --cases DIR: write each case (history, the LLM's summary, the messages it kept) as JSON, for bench/live.ts. */
const CASES = arg('cases');
/** --cases-split dev|test: with --cases, write only the cases of that set, as a full run counts them. */
const CASES_SPLIT = arg('cases-split');
const lastCut = new Map<number, number>();
/** Also report which parts of the history the LLM's summaries drew their words from. */
const SOURCES = args.includes('--sources');

// ---------- helpers ----------
function sessionFiles(root: string): string[] {
  const out: string[] = [];
  const walk = (dir: string): void => {
    let names: string[];
    try {
      names = readdirSync(dir);
    } catch {
      return;
    }
    for (const name of names.sort()) {
      const p = join(dir, name);
      let st;
      try {
        st = statSync(p);
      } catch {
        continue;
      }
      if (st.isDirectory()) {
        if (name !== 'subagents') walk(p);
      } else if (name.endsWith('.jsonl') && !name.startsWith('agent-') && name !== 'journal.jsonl') out.push(p);
    }
  };
  walk(root);
  return out;
}

/** FNV-1a, used to split sessions into a tuning set and a held-out set by file name. */
function hash(s: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h;
}
const splitOf = (file: string): 'dev' | 'test' => (hash(file.slice(file.lastIndexOf('/') + 1)) % 10 < 3 ? 'dev' : 'test');

/** All string values inside a tool input, without the key names (those come from the tool's schema, not from memory). */
function valuesText(v: unknown, out: string[] = []): string[] {
  if (typeof v === 'string') out.push(v);
  else if (Array.isArray(v)) for (const x of v) valuesText(x, out);
  else if (isObj(v)) for (const k of Object.keys(v)) valuesText(v[k], out);
  return out;
}

interface Event {
  /** 'in' is anything put in front of the model; 'out' is what the assistant itself wrote. */
  kind: 'in' | 'out';
  text: string;
}

function eventsOf(r: Obj): Event[] {
  const ev: Event[] = [];
  if (r.type === 'attachment') {
    ev.push({ kind: 'in', text: JSON.stringify(r.attachment ?? '') });
    return ev;
  }
  const m = r.message;
  if (!isObj(m)) return ev;
  const c = m.content;
  if (r.type === 'assistant') {
    if (typeof c === 'string') ev.push({ kind: 'out', text: c });
    else if (Array.isArray(c)) {
      for (const b of c) {
        if (!isObj(b)) continue;
        if (b.type === 'text' && typeof b.text === 'string') ev.push({ kind: 'out', text: b.text });
        else if (b.type === 'tool_use') ev.push({ kind: 'out', text: valuesText(b.input).join('\n') });
      }
    }
  } else if (r.type === 'user') {
    if (typeof c === 'string') ev.push({ kind: 'in', text: c });
    else if (Array.isArray(c)) {
      for (const b of c) {
        if (!isObj(b)) continue;
        if (b.type === 'text' && typeof b.text === 'string') ev.push({ kind: 'in', text: b.text });
        else if (b.type === 'tool_result') ev.push({ kind: 'in', text: textOf(b.content) });
      }
    }
  }
  return ev;
}

/** The text a model would read in a list of messages: texts, tool inputs, tool results. */
function messagesText(messages: readonly unknown[]): string {
  const parts: string[] = [];
  for (const m of messages) {
    if (!isObj(m)) continue;
    const c = m.content;
    if (typeof c === 'string') parts.push(c);
    else if (Array.isArray(c)) {
      for (const b of c) {
        if (!isObj(b)) continue;
        if (typeof b.text === 'string') parts.push(b.text);
        else if (b.type === 'tool_use') parts.push(JSON.stringify(b.input ?? ''));
        else if (b.type === 'tool_result') parts.push(textOf(b.content));
      }
    }
  }
  return parts.join('\n');
}

/** [characters of reasoning blocks, number of images and documents] in a list of messages. */
function hidden(messages: readonly unknown[]): [number, number] {
  let thinking = 0;
  let media = 0;
  for (const m of messages) {
    if (!isObj(m) || !Array.isArray(m.content)) continue;
    for (const b of m.content) {
      if (!isObj(b)) continue;
      if (b.type === 'thinking' && typeof b.thinking === 'string') thinking += b.thinking.length;
      else if (b.type === 'image' || b.type === 'document') media++;
    }
  }
  return [thinking, media];
}

const TOKEN = /[A-Za-z0-9_]{3,40}/g;

/** The words and numbers of a text, lower-cased. */
function contentTokens(text: string): Set<string> {
  const out = new Set<string>();
  TOKEN.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = TOKEN.exec(text)) !== null) out.add(m[0].toLowerCase());
  return out;
}

/** Summary word -> number of conversations whose summaries use it. Common ones are template words, not specifics. */
const summaryDf = new Map<string, Set<number>>();
let dfLimit = 1;

const AGES = [0, 2, 5, 10, 20, 50, Infinity];
const AGE_LABEL = ['last turn', '1-2 back', '3-5', '6-10', '11-20', '21-50', '51+'];
const KINDS = ['request', 'reply', 'note', 'written', 'command', 'result'] as const;
/** kind -> age bucket -> [characters, summary words found there] */
const sourceStats: Record<string, [number, number][]> = {};
for (const k of KINDS) sourceStats[k] = AGES.map(() => [0, 0]);
const sourceTotals = { words: 0, inHistory: 0, cases: 0 };
/** For long requests and replies: [characters, summary words] in the first 300 characters, the middle, the last 300. */
const posStats: Record<string, [number, number][]> = {
  request: [[0, 0], [0, 0], [0, 0]],
  reply: [[0, 0], [0, 0], [0, 0]],
};
const SRC = ['request', 'reply', 'note', 'tool input', 'command', 'written', 'result', 'not found'] as const;
/** category -> best place it appears in the history -> [needed, kept by LLM, kept by foldback] */
const neededBySrc: Record<string, [number, number, number][]> = {};
/** category -> turns back of its latest appearance -> [needed, kept by LLM, kept by foldback] */
const neededByAge: Record<string, [number, number, number][]> = {};

/** Per compaction: summary word -> [most prominent place it appears, turns back of its latest appearance, 1 if foldback's output has it]. */
const summaryWordSources: { chain: number; words: Map<string, [number, number, number]> }[] = [];

/** Where in the history do the words of the LLM's summary live, and does foldback's output have them? */
function trackSummaryWords(history: unknown[], sum: Set<string>, detTok: Set<string>, chainId: number): void {
  const msgs = normalize(history, 'anthropic');
  const turns = buildTurns(msgs, 0, msgs.length, defaultHumanText);
  const last = turns.length;
  const words = new Map<string, [number, number, number]>();
  const see = (src: number, age: number, text: string): void => {
    if (text.length === 0) return;
    for (const w of contentTokens(text)) {
      if (!sum.has(w)) continue;
      const e = words.get(w);
      if (e === undefined) words.set(w, [src, age, detTok.has(w) ? 1 : 0]);
      else {
        if (src < e[0]) e[0] = src;
        if (age < e[1]) e[1] = age;
      }
    }
  };
  for (const t of turns) {
    const a = last - t.n;
    see(0, a, t.asks.map((x) => x.text).join('\n'));
    see(1, a, t.answer.map((x) => x.text).join('\n'));
    see(2, a, t.notes.map((x) => x.text).join('\n'));
    const inputs: string[] = [];
    const commands: string[] = [];
    const written: string[] = [];
    const out: string[] = [];
    for (const c of t.calls) {
      if (isObj(c.input)) {
        for (const k of Object.keys(c.input)) {
          const v = c.input[k];
          if (typeof v === 'string') {
            if (BODY.test(k)) written.push(v);
            else if (/^(?:command|cmd|script)$/i.test(k)) commands.push(v);
            else inputs.push(v);
          } else inputs.push(valuesText(v).join('\n'));
        }
      }
      out.push(c.rText);
    }
    see(3, a, inputs.join('\n'));
    see(4, a, commands.join('\n'));
    see(5, a, written.join('\n'));
    see(6, a, out.join('\n'));
  }
  for (const w of sum) if (!words.has(w)) words.set(w, [7, -1, detTok.has(w) ? 1 : 0]);
  summaryWordSources.push({ chain: chainId, words });
}

type Cell = [number, number];
const cellOf = (table: Record<string, Cell>, key: string): Cell => (table[key] ??= [0, 0]);
/** Tables of [files, of which the session used again]. */
const fileTables: Record<string, Record<string, Cell>> = {
  'by kind and turns back': {},
  'last turn: by kind and number of touches': {},
  'last turn: by how many tool calls back': {},
  'named in prose: also touched by a tool?': {},
};

/** Which files of the history does the session use again? */
function trackFiles(history: unknown[], needed: Set<string>): void {
  const msgs = normalize(history, 'anthropic');
  const turns = buildTurns(msgs, 0, msgs.length, defaultHumanText);
  const ledger = buildLedger(turns, /todo|plan|checklist/i);
  const last = turns.length;
  let lastOrder = 0;
  for (const f of ledger.files) if (f.order > lastOrder) lastOrder = f.order;
  const ageLabel = (age: number): string => AGE_LABEL[AGES.findIndex((x) => age <= x)]!;
  const opsLabel = (n: number): string => (n >= 10 ? '10+' : n >= 4 ? '4-9' : n >= 2 ? '2-3' : '1');
  for (const f of ledger.files) {
    const hit = needed.has('f:' + baseOf(f.path)) ? 1 : 0;
    const ops = f.read + f.edit + f.write + f.search + f.run;
    const kind = ops === 0 ? 'named only' : f.edit + f.write > 0 ? 'changed' : f.read > 0 ? 'read' : f.run > 0 ? 'run only' : 'search only';
    const add = (table: string, key: string): void => {
      const c = cellOf(fileTables[table]!, key);
      c[0]++;
      c[1] += hit;
    };
    if (ops > 0) {
      const age = last - f.last;
      add('by kind and turns back', `${kind.padEnd(12)} ${ageLabel(age)}`);
      if (age === 0) {
        add('last turn: by kind and number of touches', `${kind.padEnd(12)} ${opsLabel(ops)} touches`);
        const back = lastOrder - f.order;
        add('last turn: by how many tool calls back', back <= 30 ? 'a 0-30 calls back' : back <= 100 ? 'b 31-100' : back <= 300 ? 'c 101-300' : 'd 300+');
      }
    }
    if (f.said > 0) {
      const sa = last - f.said;
      const sl = sa <= 2 ? 'a 0-2 back' : sa <= 10 ? 'b 3-10' : sa <= 50 ? 'c 11-50' : 'd 51+';
      add('named in prose: also touched by a tool?', `${sl.padEnd(10)} ${ops > 0 ? 'touched' : 'named only'}`);
    }
  }
}

/** Where in the history do the things the session went on to use live? */
function trackNeeded(history: unknown[], needed: Set<string>, llmKeys: Set<string>, detKeys: Set<string>, dumpName?: string): void {
  if (needed.size === 0) return;
  const msgs = normalize(history, 'anthropic');
  const turns = buildTurns(msgs, 0, msgs.length, defaultHumanText);
  const last = turns.length;
  const best = new Map<string, number>();
  const age = new Map<string, number>();
  const see = (src: number, turnAge: number, text: string): void => {
    if (text.length === 0) return;
    for (const k of anchorKeys(text)) {
      if (!needed.has(k)) continue;
      const b = best.get(k);
      if (b === undefined || src < b) best.set(k, src);
      const a = age.get(k);
      if (a === undefined || turnAge < a) age.set(k, turnAge);
    }
  };
  for (const t of turns) {
    const a = last - t.n;
    see(0, a, t.asks.map((x) => x.text).join('\n'));
    see(1, a, t.answer.map((x) => x.text).join('\n'));
    see(2, a, t.notes.map((x) => x.text).join('\n'));
    const inputs: string[] = [];
    const commands: string[] = [];
    const written: string[] = [];
    const out: string[] = [];
    for (const c of t.calls) {
      if (isObj(c.input)) {
        for (const k of Object.keys(c.input)) {
          const v = c.input[k];
          if (typeof v === 'string') {
            if (BODY.test(k)) written.push(v);
            else if (/^(?:command|cmd|script)$/i.test(k)) commands.push(v);
            else inputs.push(v);
          } else inputs.push(valuesText(v).join('\n'));
        }
      }
      out.push(c.rText);
    }
    see(3, a, inputs.join('\n'));
    see(4, a, commands.join('\n'));
    see(5, a, written.join('\n'));
    see(6, a, out.join('\n'));
  }
  if (DUMP !== undefined && dumpName !== undefined) {
    // Private, for reading locally: what the session used later, where it lived, and who kept it.
    const lines: string[] = [];
    for (const k of needed) {
      lines.push(`${detKeys.has(k) ? 'F' : '-'}${llmKeys.has(k) ? 'L' : '-'} ${SRC[best.get(k) ?? 7]!.padEnd(10)} age ${String(age.get(k) ?? -1).padStart(3)}  ${k}`);
    }
    lines.sort();
    writeFileSync(join(DUMP, `${dumpName}.needed.txt`), lines.join('\n') + '\n');
  }
  for (const k of needed) {
    const cat = k.charAt(0);
    const src = best.get(k) ?? 7;
    const rows = (neededBySrc[cat] ??= SRC.map(() => [0, 0, 0] as [number, number, number]));
    const row = rows[src]!;
    row[0]++;
    if (llmKeys.has(k)) row[1]++;
    if (detKeys.has(k)) row[2]++;
    const ag = age.get(k);
    if (ag === undefined) continue;
    const arows = (neededByAge[cat] ??= AGES.map(() => [0, 0, 0] as [number, number, number]));
    const arow = arows[AGES.findIndex((x) => ag <= x)]!;
    arow[0]++;
    if (llmKeys.has(k)) arow[1]++;
    if (detKeys.has(k)) arow[2]++;
  }
}
const BODY = /^(?:new_string|new_str|content|contents|file_text|insert_text|new_content|new_source|patch|diff|code|body|replacement)$/i;

/** Where in the history do the words of the LLM's summary come from? */
function trackSources(history: unknown[], summary: string): void {
  const msgs = normalize(history, 'anthropic');
  const turns = buildTurns(msgs, 0, msgs.length, defaultHumanText);
  const last = turns.length;
  const words = new Set([...contentTokens(summary)].filter((w) => w.length >= 4));
  const found = new Set<string>();
  const bucket = (age: number): number => AGES.findIndex((a) => age <= a);
  const add = (kind: string, age: number, text: string): void => {
    if (text.length === 0) return;
    const cell = sourceStats[kind]![bucket(age)]!;
    cell[0] += text.length;
    for (const w of contentTokens(text)) {
      if (words.has(w)) {
        cell[1]++;
        found.add(w);
      }
    }
  };
  const addPos = (kind: string, text: string): void => {
    if (text.length < 900) return;
    const segs = [text.slice(0, 300), text.slice(300, text.length - 300), text.slice(text.length - 300)];
    segs.forEach((s, i) => {
      const cell = posStats[kind]![i]!;
      cell[0] += s.length;
      for (const w of contentTokens(s)) if (words.has(w)) cell[1]++;
    });
  };
  for (const t of turns) {
    const age = last - t.n;
    add('request', age, t.asks.map((a) => a.text).join('\n'));
    add('reply', age, t.answer.map((a) => a.text).join('\n'));
    addPos('request', t.asks.map((a) => a.text).join('\n'));
    addPos('reply', t.answer.map((a) => a.text).join('\n'));
    add('note', age, t.notes.map((a) => a.text).join('\n'));
    const written: string[] = [];
    const commands: string[] = [];
    const resultTexts: string[] = [];
    for (const c of t.calls) {
      if (isObj(c.input)) {
        for (const k of Object.keys(c.input)) {
          const v = c.input[k];
          if (typeof v !== 'string') continue;
          if (BODY.test(k)) written.push(v);
          else if (/^(?:command|cmd|script)$/i.test(k)) commands.push(v);
        }
      }
      resultTexts.push(c.rText);
    }
    add('written', age, written.join('\n'));
    add('command', age, commands.join('\n'));
    add('result', age, resultTexts.join('\n'));
  }
  sourceTotals.words += words.size;
  sourceTotals.inHistory += found.size;
  sourceTotals.cases++;
}

interface CaseResult {
  /** Words of the LLM summary, and which of them the other outputs also contain. Kept in memory only. */
  sum: Set<string>;
  detHit: Set<string>;
  winHit: Set<string>;
  /** Which conversation the compaction belongs to (a number, not a name). */
  chain: number;
  split: 'dev' | 'test';
  first: boolean;
  trigger: string;
  precomputed: boolean;
  preTokens: number;
  llmMs: number;
  detMs: number;
  inputChars: number;
  budget: number;
  detTokens: number;
  /** Characters of readable text in each result, and what else rides along (reasoning blocks, images). */
  visDet: number;
  visLlm: number;
  hiddenDet: [number, number];
  hiddenLlm: [number, number];
  turns: number;
  /** needed anchors by category: [needed, kept by LLM, kept by foldback, kept by a plain tail window] */
  cats: Record<string, [number, number, number, number]>;
  bothKept: number;
  onlyLlm: number;
  onlyDet: number;
  neither: number;
}

interface OpenCase {
  seq: number;
  historyCount: number;
  first: boolean;
  trigger: string;
  precomputed: boolean;
  preTokens: number;
  llmMs: number;
  preservedUuids: string[];
  summary: string;
  inputsSeen: Set<string>;
  needed: Set<string>;
}

/**
 * One conversation, which Claude Code may have spread over several transcript
 * files: newer versions start a new file at each compaction, opening with the
 * compaction marker, the summary and copies of the messages it kept.
 */
interface Chain {
  /** Every conversation record so far, across all files of the chain: the full original history. */
  records: Obj[];
  seqOf: number[];
  uuidIndex: Map<string, number>;
  /** Any record's uuid (messages, attachments, system notes) -> [messages before or at it, sequence number]. */
  posOf: Map<string, [number, number]>;
  /** Anchor -> sequence number of the record it first appeared in. */
  firstSeen: Map<string, number>;
  seq: number;
  compactions: number;
  split: 'dev' | 'test';
  id: number;
}

interface FileInfo {
  file: string;
  /** Set when the file opens with a compaction marker: the last message of the conversation it continues. */
  cutUuid?: string;
}

const options: CompactOptions = {};
if (TAIL_SHARE !== undefined) options.tailShare = TAIL_SHARE;
if (TAIL_BLOCK !== undefined) options.tailBlockChars = TAIL_BLOCK;
if (WEIGHTS !== undefined) options.weights = WEIGHTS;

const results: CaseResult[] = [];
const skipped = { noHistory: 0, noSummary: 0 };
/**
 * A session resumed from an earlier point starts a new file with a copy of the
 * same compaction. Each compaction is counted once, the first time it is met.
 */
const seenSummaries = new Set<string>();
let repeats = 0;

function finish(c: OpenCase, chain: Chain): void {
  if (c.summary.length === 0) {
    skipped.noSummary++;
    return;
  }
  const history = fromClaudeCode(chain.records.slice(0, c.historyCount));
  if (history.length === 0) {
    skipped.noHistory++;
    return;
  }
  const sameAs = createHash('sha256').update(c.summary).digest('hex');
  if (seenSummaries.has(sameAs)) {
    repeats++;
    return;
  }
  seenSummaries.add(sameAs);
  const preserved: Obj[] = [];
  for (const u of c.preservedUuids) {
    const i = chain.uuidIndex.get(u);
    if (i !== undefined && i < c.historyCount) preserved.push(chain.records[i]!);
  }
  const preservedText = messagesText(preserved.map((r) => r.message));
  const llmText = c.summary + '\n' + preservedText;
  const budget = Math.ceil(c.summary.length / 4) + Math.ceil(preservedText.length / 4);

  if (CASES !== undefined && (CASES_SPLIT === undefined || chain.split === CASES_SPLIT)) {
    mkdirSync(CASES, { recursive: true });
    // a file that branches off an earlier point of the conversation has no earlier cut of its own
    const before = lastCut.get(chain.id) ?? 0;
    const prev = before < c.historyCount ? before : 0;
    writeFileSync(
      join(CASES, `c${chain.id}-k${chain.compactions}.json`),
      JSON.stringify({
        history,
        summary: c.summary,
        kept: preserved.map((r) => r.message),
        // where the part this compaction itself had to compress begins
        segmentStart: fromClaudeCode(chain.records.slice(0, prev)).length,
        // what the session did straight after the compaction
        after: fromClaudeCode(chain.records.slice(c.historyCount, c.historyCount + 120)).slice(0, 40),
        llmMs: c.llmMs,
      }),
    );
  }
  lastCut.set(chain.id, c.historyCount);
  if (SOURCES) trackSources(history, c.summary);
  const t0 = performance.now();
  const r = compact(history, { ...options, budget });
  const detMs = performance.now() - t0;
  const detText = messagesText(r.messages);
  if (DUMP !== undefined) {
    mkdirSync(DUMP, { recursive: true });
    const name = `c${chain.id}-k${chain.compactions}`;
    writeFileSync(join(DUMP, `${name}.foldback.txt`), r.digest + '\n\n===== KEPT MESSAGES =====\n' + messagesText(r.messages.slice(1)));
    writeFileSync(join(DUMP, `${name}.llm.txt`), c.summary + '\n\n===== KEPT MESSAGES =====\n' + preservedText);
  }

  // A naive rule-based baseline: keep only the last `budget` tokens of the history.
  const fullText = messagesText(history);
  const windowText = fullText.slice(Math.max(0, fullText.length - budget * 4));

  const llmKeys = anchorKeys(llmText);
  const detKeys = anchorKeys(detText);
  const winKeys = anchorKeys(windowText);
  const cats: Record<string, [number, number, number, number]> = {};
  let both = 0;
  let onlyLlm = 0;
  let onlyDet = 0;
  let neither = 0;
  for (const a of c.needed) {
    const cat = a.charAt(0);
    const row = (cats[cat] ??= [0, 0, 0, 0]);
    const l = llmKeys.has(a);
    const d = detKeys.has(a);
    row[0]++;
    if (l) row[1]++;
    if (d) row[2]++;
    if (winKeys.has(a)) row[3]++;
    if (l && d) both++;
    else if (l) onlyLlm++;
    else if (d) onlyDet++;
    else neither++;
  }
  if (SOURCES) {
    trackNeeded(history, c.needed, llmKeys, detKeys, `c${chain.id}-k${chain.compactions}`);
    trackFiles(history, c.needed);
  }
  const sum = contentTokens(c.summary);
  const detTok = contentTokens(detText);
  const winTok = contentTokens(windowText);
  const detHit = new Set<string>();
  const winHit = new Set<string>();
  for (const t of sum) {
    if (detTok.has(t)) detHit.add(t);
    if (winTok.has(t)) winHit.add(t);
    let s = summaryDf.get(t);
    if (s === undefined) summaryDf.set(t, (s = new Set()));
    s.add(chain.id);
  }
  if (SOURCES) trackSummaryWords(history, sum, detTok, chain.id);
  if (SWEEP !== undefined) {
    SWEEP.forEach((cfg, ci) => {
      Object.assign(TUNE, TUNE_BASE, cfg.tune ?? {});
      const s0 = performance.now();
      const rr = compact(history, { ...options, ...(cfg.options ?? {}), budget });
      const ms = performance.now() - s0;
      const text = messagesText(rr.messages);
      const keys = anchorKeys(text);
      const tok = contentTokens(text);
      const sc: Record<string, [number, number]> = {};
      for (const a of c.needed) {
        const row = (sc[a.charAt(0)] ??= [0, 0]);
        row[0]++;
        if (keys.has(a)) row[1]++;
      }
      const hit = new Set<string>();
      for (const t of sum) if (tok.has(t)) hit.add(t);
      sweepCases[ci]!.push({ chain: chain.id, cats: sc, hit, sum, ms });
    });
    Object.assign(TUNE, TUNE_BASE);
  }
  results.push({
    sum,
    detHit,
    winHit,
    chain: chain.id,
    split: chain.split,
    first: c.first,
    trigger: c.trigger,
    precomputed: c.precomputed,
    preTokens: c.preTokens,
    llmMs: c.llmMs,
    detMs,
    inputChars: r.stats.inputChars,
    budget,
    detTokens: r.stats.outputTokens,
    visDet: detText.length,
    visLlm: llmText.length,
    hiddenDet: hidden(r.messages.slice(1)),
    hiddenLlm: hidden(preserved.map((x) => x.message)),
    turns: r.stats.turns,
    cats,
    bothKept: both,
    onlyLlm,
    onlyDet,
    neither,
  });
}

/** Read one transcript file into its chain, scoring every compaction it records. */
async function runFile(info: FileInfo, chain: Chain): Promise<void> {
  let open: OpenCase | undefined;
  let awaitingSummary = false;
  let firstRecord = true;
  let copies = new Set<string>();

  const rl = createInterface({ input: createReadStream(info.file, { encoding: 'utf8' }), crlfDelay: Infinity });
  for await (const line of rl) {
    if (!line.startsWith('{"parentUuid"')) continue;
    let r: unknown;
    try {
      r = JSON.parse(line);
    } catch {
      continue;
    }
    if (!isObj(r) || r.isSidechain === true) continue;
    const isFirst = firstRecord;
    firstRecord = false;
    const uuid = typeof r.uuid === 'string' ? r.uuid : undefined;
    // A copy of a record from before the compaction, repeated after the marker: already in the history.
    if (uuid !== undefined && copies.has(uuid) && chain.posOf.has(uuid)) continue;

    if (r.type === 'system') {
      if (r.subtype !== 'compact_boundary') {
        if (uuid !== undefined) chain.posOf.set(uuid, [chain.records.length, chain.seq]);
        continue;
      }
      if (open !== undefined) finish(open, chain);
      const cm = isObj(r.compactMetadata) ? r.compactMetadata : {};
      const pm = isObj(cm.preservedMessages) ? cm.preservedMessages : {};
      const preservedUuids = Array.isArray(pm.uuids) ? pm.uuids.filter((u): u is string => typeof u === 'string') : [];
      let historyCount = chain.records.length;
      let seq = chain.seq;
      if (isFirst && info.cutUuid !== undefined) {
        const at = chain.posOf.get(info.cutUuid);
        if (at !== undefined) {
          historyCount = at[0];
          seq = at[1];
        }
      }
      copies = new Set(preservedUuids);
      open = {
        seq,
        historyCount,
        first: chain.compactions === 0,
        trigger: typeof cm.trigger === 'string' ? cm.trigger : '',
        precomputed: cm.precomputed === true,
        preTokens: typeof cm.preTokens === 'number' ? cm.preTokens : 0,
        llmMs: typeof cm.durationMs === 'number' ? cm.durationMs : 0,
        preservedUuids,
        summary: '',
        inputsSeen: new Set(),
        needed: new Set(),
      };
      chain.compactions++;
      awaitingSummary = true;
      continue;
    }
    if (r.type !== 'user' && r.type !== 'assistant' && r.type !== 'attachment') continue;

    if (r.type === 'user' && r.isCompactSummary === true) {
      if (open !== undefined && awaitingSummary) {
        open.summary = isObj(r.message) ? textOf(r.message.content) : '';
        awaitingSummary = false;
      }
      continue;
    }
    chain.seq++;
    for (const ev of eventsOf(r)) {
      if (ev.text.length === 0) continue;
      const keys = anchorKeys(ev.text);
      if (open !== undefined) {
        if (ev.kind === 'in') {
          for (const k of keys) open.inputsSeen.add(k);
        } else {
          for (const k of keys) {
            const seen = chain.firstSeen.get(k);
            if (seen !== undefined && seen <= open.seq && !open.inputsSeen.has(k)) open.needed.add(k);
          }
        }
      }
      for (const k of keys) if (!chain.firstSeen.has(k)) chain.firstSeen.set(k, chain.seq);
    }
    if (r.type !== 'attachment' || (isObj(r.attachment) && r.attachment.type === 'queued_command')) {
      if (uuid !== undefined) chain.uuidIndex.set(uuid, chain.records.length);
      chain.records.push(r);
      chain.seqOf.push(chain.seq);
    }
    if (uuid !== undefined) chain.posOf.set(uuid, [chain.records.length, chain.seq]);
  }
  if (open !== undefined) finish(open, chain);
}

/** The first conversation record of a file, to see whether the file opens with a compaction marker. */
async function firstRecord(file: string): Promise<Obj | undefined> {
  const rl = createInterface({ input: createReadStream(file, { encoding: 'utf8' }), crlfDelay: Infinity });
  try {
    for await (const line of rl) {
      if (!line.startsWith('{"parentUuid"')) continue;
      try {
        const r: unknown = JSON.parse(line);
        if (isObj(r) && r.isSidechain !== true) return r;
      } catch {
        // keep looking
      }
    }
  } finally {
    rl.close();
  }
  return undefined;
}

const UUID_RE = /"uuid":"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})"/g;

/** Which file holds the original of each wanted record (not a copy repeated after a compaction marker). */
async function locate(files: string[], wanted: Set<string>, copiesOf: Map<string, Set<string>>): Promise<Map<string, string>> {
  const where = new Map<string, string>();
  if (wanted.size === 0) return where;
  for (const file of files) {
    const own = copiesOf.get(file);
    const rl = createInterface({ input: createReadStream(file, { encoding: 'utf8' }), crlfDelay: Infinity });
    for await (const line of rl) {
      if (!line.startsWith('{"parentUuid"')) continue;
      UUID_RE.lastIndex = 0;
      let m: RegExpExecArray | null;
      while ((m = UUID_RE.exec(line)) !== null) {
        const u = m[1]!;
        if (!wanted.has(u) || where.has(u) || (own !== undefined && own.has(u))) continue;
        try {
          const r: unknown = JSON.parse(line);
          if (isObj(r) && r.uuid === u && r.isSidechain !== true) where.set(u, file);
        } catch {
          // not this line
        }
      }
    }
  }
  return where;
}

/** The conversation as it stood after its first `count` messages, for a file that branches off there. */
function forkChain(chain: Chain, count: number, seq: number): Chain {
  const uuidIndex = new Map<string, number>();
  for (const [u, i] of chain.uuidIndex) if (i < count) uuidIndex.set(u, i);
  const posOf = new Map<string, [number, number]>();
  for (const [u, at] of chain.posOf) if (at[0] <= count && at[1] <= seq) posOf.set(u, at);
  const firstSeen = new Map<string, number>();
  for (const [k, s] of chain.firstSeen) if (s <= seq) firstSeen.set(k, s);
  return {
    records: chain.records.slice(0, count),
    seqOf: chain.seqOf.slice(0, count),
    uuidIndex,
    posOf,
    firstSeen,
    seq,
    compactions: chain.compactions,
    split: chain.split,
    id: chain.id,
  };
}

// ---------- reporting ----------
const q = (xs: number[], p: number): number => {
  if (xs.length === 0) return NaN;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(p * s.length))]!;
};
const mean = (xs: number[]): number => (xs.length === 0 ? NaN : xs.reduce((a, b) => a + b, 0) / xs.length);
const pct = (x: number): string => (Number.isFinite(x) ? (100 * x).toFixed(1) + '%' : 'n/a');
const CATS: Record<string, string> = { p: 'file paths', f: 'file names', i: 'code names', u: 'web addresses' };

function summarise(name: string, rs: CaseResult[]): Obj {
  const out: Obj = { cases: rs.length, conversations: new Set(rs.map((r) => r.chain)).size };
  if (rs.length === 0) return out;
  const llmReal = rs.filter((r) => !r.precomputed).map((r) => r.llmMs);
  const det = rs.map((r) => r.detMs);
  out.llmMs = { n: llmReal.length, median: q(llmReal, 0.5), p90: q(llmReal, 0.9) };
  out.foldbackMs = { median: +q(det, 0.5).toFixed(1), p90: +q(det, 0.9).toFixed(1), max: +Math.max(...det).toFixed(1) };
  out.inputTokensMedian = Math.round(q(rs.map((r) => r.inputChars / 4), 0.5));
  out.budgetTokensMedian = q(rs.map((r) => r.budget), 0.5);
  out.sizeVsLlm = +mean(rs.map((r) => r.detTokens / r.budget)).toFixed(3);
  out.readableTextVsLlm = +q(rs.map((r) => r.visDet / Math.max(1, r.visLlm)), 0.5).toFixed(3);
  out.readableTextVsLlmMean = +mean(rs.map((r) => r.visDet / Math.max(1, r.visLlm))).toFixed(3);
  out.hidden = {
    foldbackReasoningCharsMean: Math.round(mean(rs.map((r) => r.hiddenDet[0]))),
    foldbackMediaMean: +mean(rs.map((r) => r.hiddenDet[1])).toFixed(2),
    llmReasoningCharsMean: Math.round(mean(rs.map((r) => r.hiddenLlm[0]))),
    llmMediaMean: +mean(rs.map((r) => r.hiddenLlm[1])).toFixed(2),
    llmReadableCharsMedian: q(rs.map((r) => r.visLlm), 0.5),
    foldbackReadableCharsMedian: q(rs.map((r) => r.visDet), 0.5),
  };
  const tot: Record<string, [number, number, number, number]> = {};
  const all: [number, number, number, number] = [0, 0, 0, 0];
  const perCase: [number, number, number][] = [];
  for (const r of rs) {
    let n = 0;
    let l = 0;
    let d = 0;
    let w = 0;
    for (const cat of Object.keys(r.cats)) {
      const row = r.cats[cat]!;
      const t = (tot[cat] ??= [0, 0, 0, 0]);
      for (let i = 0; i < 4; i++) t[i]! += row[i]!;
      n += row[0];
      l += row[1];
      d += row[2];
      w += row[3];
    }
    all[0] += n;
    all[1] += l;
    all[2] += d;
    all[3] += w;
    if (n >= 5) perCase.push([l / n, d / n, w / n]);
  }
  const recall: Obj = {
    all: { needed: all[0], llm: all[1] / all[0], foldback: all[2] / all[0], tailWindow: all[3] / all[0] },
  };
  for (const cat of Object.keys(CATS)) {
    const t = tot[cat];
    if (t !== undefined) recall[CATS[cat]!] = { needed: t[0], llm: t[1] / t[0], foldback: t[2] / t[0], tailWindow: t[3] / t[0] };
  }
  out.recallPooled = recall;
  out.recallPerCaseMean = {
    cases: perCase.length,
    llm: mean(perCase.map((x) => x[0])),
    foldback: mean(perCase.map((x) => x[1])),
    tailWindow: mean(perCase.map((x) => x[2])),
  };
  out.caseOutcomes = {
    foldbackAhead: perCase.filter((x) => x[1] > x[0]).length,
    level: perCase.filter((x) => x[1] === x[0]).length,
    llmAhead: perCase.filter((x) => x[1] < x[0]).length,
  };
  // Of the specifics in the LLM's summary, how many does each other output also have?
  let spec = 0;
  let specDet = 0;
  let specWin = 0;
  const covCase: [number, number][] = [];
  for (const r of rs) {
    let n = 0;
    let d = 0;
    let w = 0;
    for (const t of r.sum) {
      if ((summaryDf.get(t)?.size ?? 0) > dfLimit) continue;
      n++;
      if (r.detHit.has(t)) d++;
      if (r.winHit.has(t)) w++;
    }
    spec += n;
    specDet += d;
    specWin += w;
    if (n >= 20) covCase.push([d / n, w / n]);
  }
  out.llmSpecifics = {
    specifics: spec,
    foldbackHas: specDet / spec,
    tailWindowHas: specWin / spec,
    perCaseMean: { cases: covCase.length, foldback: mean(covCase.map((x) => x[0])), tailWindow: mean(covCase.map((x) => x[1])) },
  };
  const s = (f: (r: CaseResult) => number): number => rs.reduce((a, r) => a + f(r), 0);
  out.overlap = { both: s((r) => r.bothKept), onlyLlm: s((r) => r.onlyLlm), onlyFoldback: s((r) => r.onlyDet), neither: s((r) => r.neither) };

  if (!QUIET) {
    const lm = out.llmMs as { n: number; median: number; p90: number };
    const fm = out.foldbackMs as { median: number; p90: number; max: number };
    console.log(`\n=== ${name}: ${rs.length} compactions in ${out.conversations} conversations ===`);
    console.log(`conversation size   median ${out.inputTokensMedian} tokens in, ${out.budgetTokensMedian} tokens out (the size the LLM's result had)`);
    console.log(`time, LLM           median ${(lm.median / 1000).toFixed(1)} s, p90 ${(lm.p90 / 1000).toFixed(1)} s  (${lm.n} compactions not precomputed)`);
    console.log(`time, foldback      median ${fm.median} ms, p90 ${fm.p90} ms, max ${fm.max} ms`);
    console.log(`size vs LLM result  ${out.sizeVsLlm}x by foldback's own count; readable text ${out.readableTextVsLlm}x (median), ${out.readableTextVsLlmMean}x (mean)`);
    console.log(`                    ${JSON.stringify(out.hidden)}`);
    console.log('what the session went on to use, and which compacted context still had it:');
    console.log('  kind             needed     LLM   foldback   plain tail window');
    const rc = recall as Record<string, { needed: number; llm: number; foldback: number; tailWindow: number }>;
    for (const k of Object.keys(rc)) {
      const v = rc[k]!;
      console.log(`  ${k.padEnd(15)} ${String(v.needed).padStart(7)}  ${pct(v.llm).padStart(6)}  ${pct(v.foldback).padStart(8)}  ${pct(v.tailWindow).padStart(8)}`);
    }
    const pc = out.recallPerCaseMean as { cases: number; llm: number; foldback: number; tailWindow: number };
    const co = out.caseOutcomes as { foldbackAhead: number; level: number; llmAhead: number };
    console.log(`  per-compaction mean (${pc.cases} with 5+ items): LLM ${pct(pc.llm)}, foldback ${pct(pc.foldback)}, tail window ${pct(pc.tailWindow)}`);
    console.log(`  foldback ahead in ${co.foldbackAhead}, level in ${co.level}, LLM ahead in ${co.llmAhead}`);
    const ov = out.overlap as { both: number; onlyLlm: number; onlyFoldback: number; neither: number };
    console.log(`  kept by both ${ov.both}, only LLM ${ov.onlyLlm}, only foldback ${ov.onlyFoldback}, neither ${ov.neither}`);
    const ls = out.llmSpecifics as { specifics: number; foldbackHas: number; tailWindowHas: number; perCaseMean: { cases: number; foldback: number; tailWindow: number } };
    console.log(`specifics in the LLM's own summary (${ls.specifics}) that the other outputs also contain:`);
    console.log(`  foldback ${pct(ls.foldbackHas)}, plain tail window ${pct(ls.tailWindowHas)}  (per-compaction mean: ${pct(ls.perCaseMean.foldback)} vs ${pct(ls.perCaseMean.tailWindow)})`);
  }
  return out;
}

async function main(): Promise<void> {
  const files = sessionFiles(ROOT);
  const started = performance.now();

  // 1. Which files continue another file's conversation?
  const infos = new Map<string, FileInfo>();
  const copiesOf = new Map<string, Set<string>>();
  const wanted = new Set<string>();
  for (const file of files) {
    const info: FileInfo = { file };
    const r = await firstRecord(file);
    if (r !== undefined && r.type === 'system' && r.subtype === 'compact_boundary') {
      const cm = isObj(r.compactMetadata) ? r.compactMetadata : {};
      const pm = isObj(cm.preservedMessages) ? cm.preservedMessages : {};
      const uuids = Array.isArray(pm.uuids) ? pm.uuids.filter((u): u is string => typeof u === 'string') : [];
      copiesOf.set(file, new Set(uuids));
      if (typeof r.logicalParentUuid === 'string') {
        info.cutUuid = r.logicalParentUuid;
        wanted.add(r.logicalParentUuid);
      }
    }
    infos.set(file, info);
  }
  const where = await locate(files, wanted, copiesOf);
  const children = new Map<string, FileInfo[]>();
  const roots: FileInfo[] = [];
  let orphans = 0;
  for (const info of infos.values()) {
    const parent = info.cutUuid !== undefined ? where.get(info.cutUuid) : undefined;
    if (parent !== undefined && parent !== info.file) {
      const list = children.get(parent) ?? [];
      list.push(info);
      children.set(parent, list);
    } else {
      if (info.cutUuid !== undefined) orphans++;
      roots.push(info);
    }
  }
  if (!QUIET) {
    console.error(
      `${files.length} session files: ${roots.length} conversations, ${files.length - roots.length} continuation files linked, ${orphans} whose earlier file is gone (${((performance.now() - started) / 1000).toFixed(0)} s)`,
    );
  }

  // 2. Walk each conversation from its first file.
  let chosen = roots;
  if (SPLIT === 'dev' || SPLIT === 'test') chosen = chosen.filter((r) => splitOf(r.file) === SPLIT);
  if (Number.isFinite(LIMIT)) chosen = chosen.slice(0, LIMIT);
  let done = 0;
  let lost = 0;
  const walk = async (info: FileInfo, chain: Chain): Promise<void> => {
    await runFile(info, chain);
    const kids = (children.get(info.file) ?? []).filter((k) => chain.posOf.has(k.cutUuid!));
    lost += (children.get(info.file) ?? []).length - kids.length;
    kids.sort((a, b) => chain.posOf.get(a.cutUuid!)![1] - chain.posOf.get(b.cutUuid!)![1] || (a.file < b.file ? -1 : 1));
    for (let i = 0; i < kids.length; i++) {
      const kid = kids[i]!;
      const [count, seq] = chain.posOf.get(kid.cutUuid!)!;
      const atEnd = count === chain.records.length && i === kids.length - 1;
      await walk(kid, atEnd ? chain : forkChain(chain, count, seq));
    }
  };
  for (const root of chosen) {
    const chain: Chain = {
      records: [],
      seqOf: [],
      uuidIndex: new Map(),
      posOf: new Map(),
      firstSeen: new Map(),
      seq: 0,
      compactions: 0,
      split: splitOf(root.file),
      id: done,
    };
    await walk(root, chain);
    done++;
    if (!QUIET && done % 50 === 0) {
      console.error(`  ${done}/${chosen.length} conversations, ${results.length} compactions, ${((performance.now() - started) / 1000).toFixed(0)} s`);
    }
  }
  if (!QUIET) {
    console.error(
      `skipped: ${skipped.noHistory} with no earlier history on disk, ${skipped.noSummary} with no summary recorded, ${lost} continuation files that could not be placed, ${repeats} repeats of a compaction already counted`,
    );
  }

  // A summary word used in more than a quarter of the conversations is template or everyday language.
  dfLimit = Math.max(1, Math.floor(new Set(results.map((r) => r.chain)).size * 0.25));
  const report: Obj = {
    sessionFiles: files.length,
    conversations: chosen.length,
    skipped,
    repeatsLeftOut: repeats,
    all: summarise('all', results),
    first: summarise('first compaction of a conversation', results.filter((r) => r.first)),
    later: summarise('later compactions', results.filter((r) => !r.first)),
    dev: summarise('tuning set (30% of conversations)', results.filter((r) => r.split === 'dev')),
    test: summarise('held-out set (70% of conversations)', results.filter((r) => r.split === 'test')),
  };
  if (SOURCES) {
    console.log(`\n=== where the LLM's summary words come from (${sourceTotals.cases} compactions) ===`);
    console.log(`${pct(sourceTotals.inHistory / sourceTotals.words)} of the summary's words (4+ letters) appear somewhere in the history`);
    console.log('summary words found per 1,000 characters of each kind of text, by how many turns back it is:');
    console.log('  kind      ' + AGE_LABEL.map((l) => l.padStart(11)).join(''));
    for (const k of KINDS) {
      const row = sourceStats[k]!.map((c) => (c[0] === 0 ? '-' : ((1000 * c[1]) / c[0]).toFixed(1)).padStart(11)).join('');
      console.log(`  ${k.padEnd(9)} ${row}`);
    }
    console.log('characters of each kind (thousands):');
    for (const k of KINDS) {
      const row = sourceStats[k]!.map((c) => Math.round(c[0] / 1000).toString().padStart(11)).join('');
      console.log(`  ${k.padEnd(9)} ${row}`);
    }
    console.log('long requests and replies, summary words per 1,000 characters: first 300 characters / middle / last 300');
    for (const k of ['request', 'reply']) {
      const row = posStats[k]!.map((c) => (c[0] === 0 ? '-' : ((1000 * c[1]) / c[0]).toFixed(1)).padStart(9)).join('');
      console.log(`  ${k.padEnd(9)} ${row}`);
    }
    console.log('\n=== where the things the session went on to use live in the history ===');
    console.log('needed / kept by LLM / kept by foldback, by the most prominent place each one appears:');
    for (const cat of Object.keys(CATS)) {
      const rows = neededBySrc[cat];
      if (rows === undefined) continue;
      console.log(`  ${CATS[cat]}`);
      rows.forEach((r, i) => {
        if (r[0] > 0) console.log(`    ${SRC[i]!.padEnd(11)} ${String(r[0]).padStart(6)}  LLM ${pct(r[1] / r[0]).padStart(6)}  foldback ${pct(r[2] / r[0]).padStart(6)}`);
      });
    }
    console.log('needed / kept by LLM / kept by foldback, by how many turns back each one last appears:');
    for (const cat of Object.keys(CATS)) {
      const rows = neededByAge[cat];
      if (rows === undefined) continue;
      console.log(`  ${CATS[cat]}`);
      rows.forEach((r, i) => {
        if (r[0] > 0) console.log(`    ${AGE_LABEL[i]!.padEnd(11)} ${String(r[0]).padStart(6)}  LLM ${pct(r[1] / r[0]).padStart(6)}  foldback ${pct(r[2] / r[0]).padStart(6)}`);
      });
    }
    console.log("\n=== the specifics of the LLM's summaries: where they live in the history, and whether foldback has them ===");
    const bySrc: [number, number][] = SRC.map(() => [0, 0]);
    const byAge: [number, number][] = AGES.map(() => [0, 0]);
    const cross: Record<string, [number, number]> = {};
    for (const sc of summaryWordSources) {
      for (const [w, e] of sc.words) {
        if ((summaryDf.get(w)?.size ?? 0) > dfLimit) continue;
        bySrc[e[0]]![0]++;
        bySrc[e[0]]![1] += e[2];
        if (e[1] >= 0) {
          const ai = AGES.findIndex((x) => e[1] <= x);
          byAge[ai]![0]++;
          byAge[ai]![1] += e[2];
          if (e[0] <= 2) {
            const key = `${SRC[e[0]]!.padEnd(8)} ${AGE_LABEL[ai]}`;
            const c = (cross[key] ??= [0, 0]);
            c[0]++;
            c[1] += e[2];
          }
        }
      }
    }
    console.log('  by the most prominent place the word appears: words / share foldback has / words foldback lacks');
    bySrc.forEach((c, i) => {
      if (c[0] > 0) console.log(`    ${SRC[i]!.padEnd(11)} ${String(c[0]).padStart(6)}  ${pct(c[1] / c[0]).padStart(6)}  lacks ${c[0] - c[1]}`);
    });
    console.log('  by how many turns back the word last appears');
    byAge.forEach((c, i) => {
      if (c[0] > 0) console.log(`    ${AGE_LABEL[i]!.padEnd(11)} ${String(c[0]).padStart(6)}  ${pct(c[1] / c[0]).padStart(6)}  lacks ${c[0] - c[1]}`);
    });
    console.log('  words whose most prominent place is the prose, by kind and turns back');
    for (const key of Object.keys(cross).sort()) {
      const c = cross[key]!;
      console.log(`    ${key.padEnd(22)} ${String(c[0]).padStart(6)}  ${pct(c[1] / c[0]).padStart(6)}  lacks ${c[0] - c[1]}`);
    }
    console.log('\n=== which files of the history the session uses again ===');
    for (const name of Object.keys(fileTables)) {
      console.log(`  ${name}`);
      for (const key of Object.keys(fileTables[name]!).sort()) {
        const c = fileTables[name]![key]!;
        console.log(`    ${key.padEnd(40)} ${String(c[0]).padStart(7)} files, ${pct(c[1] / Math.max(1, c[0])).padStart(6)} used again (${c[1]})`);
      }
    }
    report.sources = { totals: sourceTotals, perKindByAge: sourceStats, ages: AGE_LABEL, position: posStats, neededBySrc, neededByAge };
  }
  if (SWEEP !== undefined) {
    console.log('\n=== settings compared (same compactions) ===');
    console.log('  ' + 'setting'.padEnd(34) + ['all', 'paths', 'files', 'names', 'web', 'mean', 'LLM-spec', 'p90 ms'].map((h) => h.padStart(9)).join(''));
    const table: Obj[] = [];
    SWEEP.forEach((cfg, ci) => {
      const cases = sweepCases[ci]!;
      const tot: Record<string, [number, number]> = { p: [0, 0], f: [0, 0], i: [0, 0], u: [0, 0] };
      const per: number[] = [];
      let specs = 0;
      let specHit = 0;
      for (const sc of cases) {
        let n = 0;
        let k = 0;
        for (const cat of Object.keys(sc.cats)) {
          const row = sc.cats[cat]!;
          (tot[cat] ??= [0, 0])[0] += row[0];
          tot[cat]![1] += row[1];
          n += row[0];
          k += row[1];
        }
        if (n >= 5) per.push(k / n);
        for (const t of sc.sum) {
          if ((summaryDf.get(t)?.size ?? 0) > dfLimit) continue;
          specs++;
          if (sc.hit.has(t)) specHit++;
        }
      }
      const all = Object.values(tot).reduce((a, b) => [a[0] + b[0], a[1] + b[1]] as [number, number], [0, 0] as [number, number]);
      const cell = (r: [number, number]): string => pct(r[1] / Math.max(1, r[0])).padStart(9);
      console.log(
        '  ' + cfg.name.padEnd(34) + cell(all) + cell(tot.p!) + cell(tot.f!) + cell(tot.i!) + cell(tot.u!) +
          pct(mean(per)).padStart(9) + pct(specHit / Math.max(1, specs)).padStart(9) + q(cases.map((x) => x.ms), 0.9).toFixed(0).padStart(9),
      );
      table.push({ name: cfg.name, all: all[1] / Math.max(1, all[0]), tot, perCompactionMean: mean(per), llmSpecifics: specHit / Math.max(1, specs) });
    });
    report.sweep = table;
  }
  if (OUT !== undefined) {
    mkdirSync(dirname(OUT), { recursive: true });
    writeFileSync(OUT, JSON.stringify(report, null, 2) + '\n');
  }
  if (QUIET) console.log(JSON.stringify(report));
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
