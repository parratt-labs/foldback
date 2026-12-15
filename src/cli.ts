#!/usr/bin/env node
/// <reference types="node" />
/**
 * The `foldback` command: fold a chat file, read back what a digest cut, and
 * add up how long Claude Code's own compactions made you wait.
 *
 * Everything is read from this machine's disk. Nothing is sent anywhere.
 */
import { existsSync, readFileSync, readSync, statSync } from 'node:fs';
import { resolve } from 'node:path';
import { fromClaudeCode } from './claude-code.js';
import { compact } from './compact.js';
import { detectFormat, isObj, normalize } from './normalize.js';
import { label, recall } from './recall.js';
import { countWaits, eachLine, newestSession, parseLine, projectsDir, readSession } from './session.js';
import { estimateFoldTokens } from './tokens.js';
import type { Archive, Format } from './types.js';

type Obj = Record<string, unknown>;

const HELP = `foldback: instant chat compaction, with no model call

  npx foldback <file>       fold a chat: a Claude Code transcript (.jsonl) or a JSON list of messages
  npx foldback --last       fold your newest Claude Code session for this folder
  npx foldback waits        add up how long Claude Code's own compactions have made you wait

  npx foldback recall <file> t12                  read back what a digest cut: t12, m340 or m340.2
  npx foldback recall <file> --query "rate limit" search everything that was cut

Options
  --budget <tokens>   the size to fold down to (default 20000; 20k works too)
  --json              print the folded messages as JSON, ready to send to a model
  --stats             print the numbers only
  --last              use the newest Claude Code session in place of <file>
  --chars <n>         with recall: the longest reply, in characters (default 6000)
  -                   read the chat from standard input:  cat chat.json | npx foldback -

Everything runs on this machine. Nothing is sent anywhere.
`;

/** Ends the command with a message for the person, not a stack trace. */
class Stop extends Error {
  readonly code: number;
  constructor(message: string, code = 1) {
    super(message);
    this.code = code;
  }
}

// ---------- arguments ----------

interface Args {
  words: string[];
  last: boolean;
  json: boolean;
  stats: boolean;
  help: boolean;
  version: boolean;
  budget: number;
  query?: string;
  chars?: number;
}

function wholeNumber(flag: string, text: string): number {
  const m = /^(\d+(?:\.\d+)?)([km]?)$/i.exec(text.replace(/[_,]/g, ''));
  const n = m === null ? NaN : Math.round(Number(m[1]) * (m[2] === '' ? 1 : m[2]!.toLowerCase() === 'k' ? 1e3 : 1e6));
  if (!Number.isFinite(n) || n <= 0) throw new Stop(`${flag} needs a number above zero, like 20000 or 20k. Got "${text}".`, 2);
  return n;
}

function parseArgs(argv: readonly string[]): Args {
  const a: Args = { words: [], last: false, json: false, stats: false, help: false, version: false, budget: 20_000 };
  for (let i = 0; i < argv.length; i++) {
    const raw = argv[i]!;
    const eq = raw.startsWith('--') ? raw.indexOf('=') : -1;
    const flag = eq === -1 ? raw : raw.slice(0, eq);
    const next = (): string => {
      if (eq !== -1) return raw.slice(eq + 1);
      const v = argv[++i];
      if (v === undefined) throw new Stop(`${flag} needs a value.`, 2);
      return v;
    };
    switch (flag) {
      case '--last':
        a.last = true;
        break;
      case '--json':
        a.json = true;
        break;
      case '--stats':
        a.stats = true;
        break;
      case '-h':
      case '--help':
        a.help = true;
        break;
      case '-v':
      case '--version':
        a.version = true;
        break;
      case '--budget':
        a.budget = wholeNumber(flag, next());
        break;
      case '--chars':
        a.chars = wholeNumber(flag, next());
        break;
      case '--query':
        a.query = next();
        break;
      default:
        if (raw !== '-' && raw.startsWith('-')) throw new Stop(`Unknown option ${raw}. Run: npx foldback --help`, 2);
        a.words.push(raw);
    }
  }
  return a;
}

// ---------- opening a chat ----------

interface Chat {
  history: unknown[];
  /** The file `recall` can read this chat from again. Missing for standard input. */
  path?: string;
  files: number;
  bytes: number;
  readMs: number;
  note?: string;
}

/** True when a file is a Claude Code transcript: one JSON record a line, each with a type and an id. */
function isTranscript(file: string): boolean {
  let looked = 0;
  let yes = false;
  eachLine(file, (line) => {
    const r = parseLine(line);
    if (r !== undefined && typeof r.type === 'string' && (typeof r.uuid === 'string' || typeof r.sessionId === 'string')) yes = true;
    return !yes && ++looked < 40;
  });
  return yes;
}

/** Messages from the text of a chat file: a JSON list, an object holding one, or one JSON message a line. */
function messagesFrom(text: string): unknown[] {
  const t = text.trim();
  if (t.length === 0) return [];
  try {
    const v: unknown = JSON.parse(t);
    if (Array.isArray(v)) return v;
    if (isObj(v)) {
      for (const k of ['messages', 'input', 'history', 'items']) {
        const list = v[k];
        if (Array.isArray(list)) return list;
      }
    }
    return [];
  } catch {
    // not one JSON value: one a line, then
  }
  const rows: Obj[] = [];
  for (const line of t.split('\n')) {
    try {
      const r: unknown = JSON.parse(line);
      if (isObj(r)) rows.push(r);
    } catch {
      // skip
    }
  }
  const transcript = rows.some((r) => typeof r.type === 'string' && (typeof r.uuid === 'string' || typeof r.sessionId === 'string'));
  return transcript ? fromClaudeCode(rows) : rows;
}

/**
 * All of standard input. A pipe whose other end is still writing can answer
 * "nothing yet" where a file would wait, so that answer is waited out.
 */
function readStdin(): string {
  const parts: Buffer[] = [];
  const buf = Buffer.allocUnsafe(1 << 16);
  const pause = new Int32Array(new SharedArrayBuffer(4));
  for (;;) {
    let n: number;
    try {
      n = readSync(0, buf, 0, buf.length, null);
    } catch (e) {
      const code = (e as NodeJS.ErrnoException).code;
      if (code === 'EAGAIN') {
        Atomics.wait(pause, 0, 0, 5);
        continue;
      }
      if (code === 'EOF') break;
      throw e;
    }
    if (n === 0) break;
    parts.push(Buffer.from(buf.subarray(0, n)));
  }
  return Buffer.concat(parts).toString('utf8');
}

function openChat(a: Args, file: string | undefined): Chat {
  const t0 = performance.now();
  if (a.last) {
    const s = newestSession(process.cwd());
    if (s === undefined) throw new Stop(`No Claude Code sessions found in ${projectsDir()}. Pass a chat file instead.`);
    const session = readSession(s.file);
    return {
      history: fromClaudeCode(session.records),
      path: s.file,
      files: session.files.length,
      bytes: session.bytes,
      readMs: performance.now() - t0,
      note: s.current === true
        ? 'This is the Claude Code session the command was run from.'
        : s.here
          ? undefined
          : s.above !== undefined
            ? `No session was started in this folder, so this is the newest one from ${s.above}.`
            : 'No session was started in this folder, so this is the newest one on this machine.',
    };
  }
  if (file === undefined) throw new Stop(HELP, 2);
  if (file === '-') {
    const text = readStdin();
    return { history: messagesFrom(text), files: 0, bytes: Buffer.byteLength(text), readMs: performance.now() - t0 };
  }
  const path = resolve(file);
  if (!existsSync(path) || !statSync(path).isFile()) throw new Stop(`There is no file at ${path}.`);
  if (isTranscript(path)) {
    const session = readSession(path);
    return { history: fromClaudeCode(session.records), path, files: session.files.length, bytes: session.bytes, readMs: performance.now() - t0 };
  }
  const text = readFileSync(path, 'utf8');
  return { history: messagesFrom(text), path, files: 1, bytes: Buffer.byteLength(text), readMs: performance.now() - t0 };
}

// ---------- printing ----------

const count = (n: number): string => Math.round(n).toLocaleString('en-US');

const tokens = (n: number): string =>
  n >= 999_500 ? `${(n / 1e6).toFixed(1)}M` : n >= 99_950 ? `${Math.round(n / 1e3)}k` : n >= 1000 ? `${(n / 1e3).toFixed(1)}k` : String(Math.round(n));

const megabytes = (bytes: number): string =>
  bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : bytes >= 1e6 ? `${Math.round(bytes / 1e6)} MB` : `${Math.max(1, Math.round(bytes / 1e3))} kB`;

function span(ms: number): string {
  if (ms < 1000) return `${ms < 10 ? ms.toFixed(1) : Math.round(ms)} ms`;
  if (ms < 60_000) return `${(ms / 1000).toFixed(1)} s`;
  if (ms < 3_600_000) {
    const s = Math.round(ms / 1000);
    return `${Math.floor(s / 60)} min ${s % 60} s`;
  }
  const min = Math.round(ms / 60_000);
  return `${Math.floor(min / 60)} h ${min % 60} min`;
}

const files = (n: number): string => (n === 1 ? '1 file' : `${n} files`);

/** Messages as plain text, one block after another, labelled the way `recall` labels them. */
function asText(messages: readonly unknown[], format: Format): string {
  const out: string[] = [];
  for (const m of normalize(messages, format)) {
    for (const b of m.blocks) {
      if (b.kind === 'thinking') continue;
      if (b.kind === 'media') out.push(`${label(m, b)}: ${b.text.length > 0 ? b.text : '[not shown]'}`);
      else if (b.text.length > 0) out.push(`${label(m, b)}: ${b.text}`);
    }
  }
  return out.join('\n\n');
}

/** What a digest made by this command tells its reader to do to open a ref: there is no recall tool, but there is a shell. */
const hintFor = (path: string): string =>
  `run \`npx foldback recall ${JSON.stringify(path)} t12\` in a shell, with the ref you want, or with \`--query "some words"\` in place of the ref`;

function version(): string {
  // dist/cli.js sits one folder below package.json; the test build sits two below
  for (const up of ['../package.json', '../../package.json']) {
    try {
      const pkg: unknown = JSON.parse(readFileSync(new URL(up, import.meta.url), 'utf8'));
      if (isObj(pkg) && pkg.name === 'foldback' && typeof pkg.version === 'string') return pkg.version;
    } catch {
      // try the next one
    }
  }
  return '';
}

// ---------- the commands ----------

function runFold(a: Args): void {
  if (a.words.length > 1) throw new Stop(`One chat at a time: got ${a.words.length} files.`, 2);
  const chat = openChat(a, a.words[0]);
  if (chat.history.length === 0) throw new Stop(`No messages found in ${chat.path ?? 'the input'}.`);

  const t0 = performance.now();
  const r = compact(chat.history, {
    budget: a.budget,
    countTokens: estimateFoldTokens,
    ...(chat.path === undefined ? { recallToolName: false as const } : { recallHint: hintFor(chat.path) }),
  });
  const ms = performance.now() - t0;

  const before = Math.ceil(r.stats.inputChars / 3);
  const numbers: string[] = [];
  if (r.stats.compacted) {
    numbers.push(
      `foldback folded ${count(r.stats.messages)} messages (about ${tokens(before)} tokens) into about ${tokens(r.stats.outputTokens)} tokens in ${span(ms)}. No model call.`,
    );
  } else {
    numbers.push(
      `This chat is about ${tokens(before)} tokens (${count(r.stats.messages)} messages), so it already fits in ${count(a.budget)}. Nothing was folded. A smaller --budget folds it.`,
    );
  }
  if (chat.path !== undefined) numbers.push(`Read ${files(chat.files)} (${megabytes(chat.bytes)}) in ${span(chat.readMs)}: ${chat.path}`);
  if (chat.note !== undefined) numbers.push(chat.note);

  if (a.stats) {
    process.stdout.write(numbers.join('\n') + '\n');
    return;
  }
  if (a.json) {
    process.stdout.write(JSON.stringify(r.messages) + '\n');
  } else if (!r.stats.compacted) {
    process.stdout.write(asText(r.messages, r.archive.format) + '\n');
  } else {
    const at = r.messages.findIndex((m) => isObj(m) && m.content === r.digest);
    const recent = asText(r.messages.slice(at + 1), r.archive.format);
    process.stdout.write(r.digest + (recent.length > 0 ? '\n\n' + recent : '') + '\n');
  }
  // The numbers come last, where a terminal still shows them once the chat has scrolled by,
  // and on the error stream, so that piping the output somewhere carries the chat alone.
  process.stderr.write((process.stdout.isTTY ? '\n' : '') + numbers.join('\n') + '\n');
}

function runRecall(a: Args): void {
  const words = a.words.slice(1);
  const file = a.last ? undefined : words.shift();
  if (!a.last && file === undefined) throw new Stop('recall needs the chat file the digest was made from, or --last.', 2);
  const chat = openChat(a, file);
  if (chat.history.length === 0) throw new Stop(`No messages found in ${chat.path ?? 'the input'}.`);
  const archive: Archive = { v: 1, format: detectFormat(chat.history), messages: chat.history };
  const ref = a.query === undefined && words.length === 1 && /^[tm]\d+(\.\d+)?$/.test(words[0]!) ? words[0] : undefined;
  const query = a.query ?? (ref === undefined && words.length > 0 ? words.join(' ') : undefined);
  if (ref === undefined && query === undefined) {
    throw new Stop('recall needs a ref from the digest (t12, m340 or m340.2) or --query "some words".', 2);
  }
  const text = recall(archive, { ...(ref !== undefined ? { ref } : { query }), ...(a.chars !== undefined ? { maxChars: a.chars } : {}) });
  process.stdout.write(text + '\n');
}

function runWaits(a: Args): void {
  const w = countWaits();
  if (a.json) {
    process.stdout.write(JSON.stringify(w) + '\n');
    return;
  }
  if (w.sessionFiles === 0) {
    process.stdout.write(`No Claude Code sessions found in ${projectsDir()}.\n`);
    return;
  }
  const out: string[] = [];
  if (w.compactions === 0) {
    out.push('Claude Code has not made you wait for a compaction yet.');
  } else {
    const times = w.compactions === 1 ? 'once' : `${count(w.compactions)} times`;
    out.push(`Claude Code compacted your chats ${times} on this machine. You waited ${span(w.waitedMs)} for it.`);
    if (w.compactions > 1) out.push(`A typical one took ${span(w.medianMs)}. The longest took ${span(w.longestMs)}.`);
    if (w.preparedAhead > 0) {
      const one = w.preparedAhead === 1;
      out.push(`(${count(w.preparedAhead)} more ${one ? 'was' : 'were'} prepared ahead of time and ${one ? 'is' : 'are'} not counted.)`);
    }
    out.push('');
    out.push('foldback does the same job with plain code, in a fraction of a second.');
    out.push('Time it on your newest session:  npx foldback --last --stats');
  }
  out.push('');
  out.push(`Read ${count(w.sessionFiles)} session files (${megabytes(w.bytes)}) in ${span(w.scanMs)}. Nothing left this machine.`);
  process.stdout.write(out.join('\n') + '\n');
}

function main(argv: readonly string[]): void {
  const a = parseArgs(argv);
  if (a.version) {
    process.stdout.write(version() + '\n');
    return;
  }
  // Standard input is read only when asked for with "-". The bare command never waits on it:
  // a shell run by a program (an agent's, say) can hold it open with nothing coming.
  if (a.help || (a.words.length === 0 && !a.last)) {
    process.stdout.write(HELP);
    return;
  }
  if (a.words[0] === 'waits') runWaits(a);
  else if (a.words[0] === 'recall') runRecall(a);
  else runFold(a);
}

// `npx foldback --last | head` closes the pipe early; that is not an error
process.stdout.on('error', (e: NodeJS.ErrnoException) => {
  if (e.code === 'EPIPE') process.exit(0);
  throw e;
});

try {
  main(process.argv.slice(2));
} catch (e) {
  if (!(e instanceof Stop)) throw e;
  process.stderr.write(e.message + (e.message.endsWith('\n') ? '' : '\n'));
  process.exitCode = e.code;
}
