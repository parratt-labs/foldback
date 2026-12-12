import { basename } from './anchors.js';
import { errorLine, inputCommand, inputPaths, opOf, recency } from './ledger.js';
import type { CommandEntry, DirEntry, ErrorEntry, FileEntry, Ledger, StateEntry, WebEntry } from './ledger.js';
import type { CallInfo, Note, Turn } from './turns.js';
import type { SectionWeights } from './types.js';

export const DEFAULT_WEIGHTS: SectionWeights = {
  requests: 0.28,
  work: 0.14,
  files: 0.27,
  commands: 0.04,
  web: 0.05,
  errors: 0.03,
  state: 0.05,
  terms: 0.14,
};

/**
 * Internal constants, fixed in a release. They were set on a tuning set of
 * recorded conversations (see bench/); the benchmark can override them.
 */
export const TUNE = {
  /** Turns after which a request, or a reply, gets half the room of the newest one. */
  askHalfLife: 10,
  answerHalfLife: 3,
  /** Shortest a clipped request, or reply, may be. Below this the reader learns nothing, so the turn is left out instead. */
  askFloor: 100,
  answerFloor: 160,
  /** Share of a clipped request, or reply, taken from its opening; the rest comes from its end. */
  askHead: 0.55,
  answerHead: 0.5,
  /** Share of the timeline's text room spent on the step-by-step log of the most recent tool calls and notes. */
  stepShare: 0.2,
  /** Longest note and longest tool call line in that log. */
  noteCap: 240,
  callCap: 150,
  /** File ranking: how fast a tool touch and a mention in prose fade, and what each is worth. */
  touchHalfLife: 1.5,
  saidHalfLife: 8,
  saidWeight: 0.8,
  changeWeight: 0.5,
  runWeight: 0.8,
  /** A file touched once counts this much of one touched four times or more. */
  onceWeight: 0.4,
  /** Extra weight for the files touched by the most recent tool calls, and how many calls it fades over. */
  orderWeight: 0.4,
  orderHalfLife: 30,
  /** Names defined that are shown next to a file. */
  fileNames: 3,
};

/** Tidy whitespace without changing a word. */
export function squeeze(text: string): string {
  return text.replace(/[ \t]+$/gm, '').replace(/\n{3,}/g, '\n\n').trim();
}

const digits = (n: number): number => String(n).length;

/**
 * Keep the start and the end of a long text and say how much was cut between
 * them, with the ref of the original when one is given. Never longer than `max`.
 */
export function clip(text: string, max: number, ref?: string, headShare = 0.7): string {
  if (text.length <= max) return text;
  if (max <= 0) return '';
  // Cutting less than the marker costs is pointless.
  if (text.length <= max + 24 && ref === undefined) return text;
  const pointer = ref !== undefined ? `, recall ${ref}` : '';
  const markerLen = 14 + digits(text.length) + pointer.length;
  const keep = max - markerLen;
  if (keep < 16) return max > 1 ? text.slice(0, max - 1) + '…' : '…';
  let headLen = Math.ceil(keep * headShare);
  let tailLen = keep - headLen;
  // prefer to break at whitespace
  const hs = text.lastIndexOf(' ', headLen);
  const hn = text.lastIndexOf('\n', headLen);
  const hb = Math.max(hs, hn);
  if (hb > headLen - 24 && hb > 0) headLen = hb;
  const tailStart = text.length - tailLen;
  const ts = text.indexOf(' ', tailStart);
  const tn = text.indexOf('\n', tailStart);
  const tb = ts === -1 ? tn : tn === -1 ? ts : Math.min(ts, tn);
  if (tb !== -1 && tb < tailStart + 24) tailLen = text.length - tb - 1;
  const cut = text.length - headLen - tailLen;
  return `${text.slice(0, headLen)} …(+${cut} chars${pointer})… ${tailLen > 0 ? text.slice(text.length - tailLen) : ''}`;
}

/**
 * Per-item character caps that share `quota` in proportion to `weights`.
 * No item gets more than it needs, and each gets at least `floor` when that fits.
 */
export function shareOut(
  lengths: readonly number[],
  weights: readonly number[],
  quota: number,
  floor: number,
): number[] {
  const n = lengths.length;
  let total = 0;
  for (let i = 0; i < n; i++) total += lengths[i]!;
  if (total <= quota) return lengths.slice();
  if (quota <= 0) return lengths.map(() => 0);
  let floorSum = 0;
  for (let i = 0; i < n; i++) floorSum += Math.min(lengths[i]!, floor);
  const f = floorSum > quota ? Math.floor((floor * quota) / floorSum) : floor;
  const used = (c: number): number => {
    let u = 0;
    for (let i = 0; i < n; i++) u += Math.min(lengths[i]!, Math.max(f, Math.floor(c * weights[i]!)));
    return u;
  };
  let hi = 64;
  while (used(hi) <= quota && hi < 1e12) hi *= 2;
  let lo = 0;
  for (let k = 0; k < 48; k++) {
    const mid = (lo + hi) / 2;
    if (used(mid) <= quota) lo = mid;
    else hi = mid;
  }
  return lengths.map((l, i) => Math.min(l, Math.max(f, Math.floor(lo * weights[i]!))));
}

/**
 * Shorten a text for the timeline. A short allowance keeps the opening,
 * cut at a sentence end where there is one, because a request or a reply
 * leads with its point. A longer allowance keeps the opening and the end.
 */
export function lead(text: string, max: number, headShare = 0.7): string {
  if (text.length <= max + 24) return text;
  if (max >= 240) return clip(text, max, undefined, headShare);
  if (max < 48) return '';
  let cut = max - 16 - digits(text.length);
  const slice = text.slice(0, cut);
  const stop = Math.max(
    slice.lastIndexOf('. '),
    slice.lastIndexOf('.\n'),
    slice.lastIndexOf('! '),
    slice.lastIndexOf('? '),
    slice.lastIndexOf('\n'),
  );
  if (stop > cut * 0.5) cut = stop + 1;
  else {
    const sp = slice.lastIndexOf(' ');
    if (sp > cut * 0.6) cut = sp;
  }
  const kept = text.slice(0, cut).trimEnd();
  return `${kept} …(+${text.length - kept.length} chars)`;
}

const joinNotes = (notes: readonly Note[], sep: string): string =>
  squeeze(notes.map((n) => n.text).join(sep));

/** `mcp__server__do_thing` reads better as `do_thing`. */
function shortTool(name: string): string {
  const i = name.lastIndexOf('__');
  return i !== -1 && i + 2 < name.length ? name.slice(i + 2) : name;
}

function callLine(turn: Turn): string {
  if (turn.calls.length === 0) return '';
  const counts = new Map<string, number>();
  let failed = 0;
  for (const c of turn.calls) {
    const k = shortTool(c.name);
    counts.set(k, (counts.get(k) ?? 0) + 1);
    if (c.error) failed++;
  }
  const parts = [...counts.entries()].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1));
  const shown = parts.slice(0, 4).map(([k, v]) => (v > 1 ? `${k}×${v}` : k));
  const rest = parts.length - shown.length;
  let line = `did: ${turn.calls.length} call${turn.calls.length === 1 ? '' : 's'} · ${shown.join(' ')}`;
  if (rest > 0) line += ` +${rest} more tool${rest === 1 ? '' : 's'}`;
  if (failed > 0) line += ` · ${failed} failed`;
  const changed: string[] = [];
  for (const c of turn.calls) {
    const op = opOf(c.name, c.input);
    if (op !== 'edit' && op !== 'write') continue;
    for (const p of inputPaths(c.input)) {
      const b = basename(p);
      if (changed.indexOf(b) === -1) changed.push(b);
    }
  }
  if (changed.length > 0) {
    line += ` · changed ${changed.slice(0, 3).join(', ')}${changed.length > 3 ? ` +${changed.length - 3}` : ''}`;
  }
  return line;
}

interface Row {
  turn: Turn;
  ask: string;
  answer: string;
  did: string;
  /** Lines of the step log shown for this turn, oldest first, and how many earlier steps were left out. */
  steps: string[];
  stepsCut: number;
}

function oneLine(text: string, max: number): string {
  const nl = text.indexOf('\n');
  const first = (nl === -1 ? text : text.slice(0, nl)).replace(/\s+/g, ' ').trim();
  const more = nl !== -1 && text.slice(nl).trim().length > 0;
  if (first.length > max) return first.slice(0, max - 1) + '…';
  return more ? first + ' …' : first;
}

/** Where paths and commands are shown relative to: the root of the files, and the folder most commands ran from. */
export interface Base {
  root: string;
  cwd: string;
}

/**
 * Drop a leading `cd <folder> &&` when the digest already names that folder
 * (the file root, or the folder most commands ran from). A folder under the
 * root is shown relative.
 */
function stripCd(cmd: string, base: Base): string {
  if (base.root.length === 0 && base.cwd.length === 0) return cmd;
  const m = /^\s*cd\s+(?:"([^"]*)"|'([^']*)'|(\S+))\s*(?:&&|;)\s*/.exec(cmd);
  if (m === null) return cmd;
  const dir = m[1] ?? m[2] ?? m[3] ?? '';
  const d = dir.endsWith('/') ? dir : dir + '/';
  if (d === base.root || (base.cwd.length > 0 && d === base.cwd + '/')) return cmd.slice(m[0].length);
  if (base.root.length > 0 && d.startsWith(base.root)) return `cd ${d.slice(base.root.length, -1)} && ${cmd.slice(m[0].length)}`;
  return cmd;
}

const relTo = (path: string, root: string): string =>
  root.length > 0 && path.startsWith(root) && path.length > root.length ? path.slice(root.length) : path;

const WRITTEN_KEY =
  /^(?:new_string|new_str|old_string|old_str|content|contents|file_text|insert_text|new_content|new_source|patch|diff|code|body|replacement)$/i;

/** The short string arguments of a tool call that are not file paths or text being written. */
function argGist(input: unknown, skip: readonly string[], max: number): string {
  const parts: string[] = [];
  const walk = (v: unknown, depth: number): void => {
    if (typeof v !== 'object' || v === null) return;
    if (Array.isArray(v)) {
      for (const x of v) {
        if (typeof x === 'string') add(x);
        else if (depth < 2) walk(x, depth + 1);
      }
      return;
    }
    const o = v as Record<string, unknown>;
    for (const k of Object.keys(o)) {
      const x = o[k];
      if (typeof x === 'string') {
        if (!WRITTEN_KEY.test(k)) add(x);
      } else if (depth < 2) walk(x, depth + 1);
    }
  };
  const add = (x: string): void => {
    if (x.length === 0 || skip.indexOf(x) !== -1) return;
    parts.push(oneLine(x, 90));
  };
  if (typeof input === 'string') add(input);
  else walk(input, 0);
  const text = parts.join(' · ');
  return text.length > max ? text.slice(0, max - 1) + '…' : text;
}

/** One tool call as one line: what was run or touched, and how it failed if it did. */
function callGist(c: CallInfo, base: Base): string {
  const name = shortTool(c.name);
  const cmd = inputCommand(c.name, c.input);
  let s: string;
  if (cmd !== undefined) s = `$ ${oneLine(stripCd(cmd, base), TUNE.callCap)}`;
  else {
    const named = inputPaths(c.input);
    const shown = named.slice(0, 2).map((p) => relTo(p, base.root));
    const rest = argGist(c.input, named, Math.max(0, TUNE.callCap - shown.join(', ').length - name.length - 4));
    s = name;
    if (shown.length > 0) s += ` ${shown.join(', ')}${named.length > 2 ? ` +${named.length - 2}` : ''}`;
    if (rest.length > 0) s += shown.length > 0 ? ` · ${rest}` : ` ${rest}`;
  }
  if (c.error) s += ` ✗ ${oneLine(errorLine(c.rText), 110)}`;
  // The ref of the result, so the output of any listed call is one recall away.
  s += c.rMsg === -1 ? ' (no result yet)' : ` [m${c.rMsg}.${c.rBlock}]`;
  return s;
}

/** A turn's notes and tool calls in the order they happened, one line each. */
function stepsOf(turn: Turn, base: Base, withAnswer: boolean): string[] {
  const items: { msg: number; block: number; text: string }[] = [];
  for (const n of withAnswer ? [...turn.notes, ...turn.answer] : turn.notes) {
    const t = squeeze(n.text).replace(/\s*\n\s*/g, ' ');
    if (t.length > 0) items.push({ msg: n.msg, block: n.block, text: `~ ${lead(t, TUNE.noteCap, 0.6)}` });
  }
  for (const c of turn.calls) items.push({ msg: c.msg, block: c.block, text: `> ${callGist(c, base)}` });
  items.sort((x, y) => x.msg - y.msg || x.block - y.block);
  return items.map((i) => i.text);
}

/**
 * The conversation as one entry per turn: what was asked, what was done, what
 * was answered. The most recent turns also list their tool calls and working
 * notes step by step, because that is where the work in progress lives.
 */
export function renderTimeline(
  turns: readonly Turn[],
  quota: number,
  w: SectionWeights,
  base: Base = { root: '', cwd: '' },
): string {
  if (turns.length === 0 || quota < 40) return '';
  const last = turns[turns.length - 1]!.n;
  // The newest turn may still be going: its last note is then a step, not a closing reply.
  const open = (turn: Turn): boolean => turn.unfinished && turn.n === last;
  let rows: Row[] = turns.map((turn) => ({
    turn,
    ask: turn.asks.length > 0 ? joinNotes(turn.asks, '\n(typed later, mid-task) ') : '',
    answer: open(turn) ? '' : joinNotes(turn.answer, '\n'),
    did: callLine(turn),
    steps: [],
    stepsCut: 0,
  }));

  const title = '## Timeline\nOne entry per turn. In the latest turns, lines starting with > are tool calls (✗ failed, the ref is the result) and ~ are working notes.\n';
  const stub = (r: Row): number =>
    8 + digits(r.turn.n) + (r.ask.length > 0 ? 6 : 16) + (r.did.length > 0 ? r.did.length + 1 : 0) + (r.answer.length > 0 ? 12 : 0);
  const room = quota - title.length;
  const share = w.requests + w.work > 0 ? w.requests / (w.requests + w.work) : 0.5;
  let stubs = 0;
  for (const r of rows) stubs += stub(r);
  // A request cut to a few words tells the reader nothing. So a turn is listed
  // only while every listed request can keep a readable length; when there are
  // too many turns for that, the oldest ones after the first go, and say so.
  let askFloors = 0;
  for (const r of rows) askFloors += Math.min(r.ask.length, TUNE.askFloor);
  const tooMany = (): boolean =>
    stubs > room * 0.4 || askFloors > (room - stubs) * (1 - TUNE.stepShare) * share;
  let omitted = '';
  if (tooMany()) {
    // 1. oldest turns lose their "did" line
    for (let i = 0; i < rows.length && tooMany(); i++) {
      const r = rows[i]!;
      if (r.did.length > 0) {
        stubs -= r.did.length + 1;
        r.did = '';
      }
    }
    // 2. then the oldest turns after the first are dropped whole
    if (tooMany() && rows.length > 2) {
      let drop = 0;
      while (tooMany() && 1 + drop < rows.length - 1) {
        const r = rows[1 + drop]!;
        stubs -= stub(r);
        askFloors -= Math.min(r.ask.length, TUNE.askFloor);
        drop++;
      }
      if (drop > 0) {
        const first = rows[1]!.turn.n;
        const lastDropped = rows[drop]!.turn.n;
        omitted = `[t${first}${lastDropped !== first ? `-t${lastDropped}` : ''}] ${drop} turn${drop === 1 ? '' : 's'} not listed here\n`;
        rows = [rows[0]!, ...rows.slice(1 + drop)];
        stubs += omitted.length;
      }
    }
  }

  let textRoom = Math.max(0, room - stubs);

  // The step log: walk back from the newest step until its room is used. It
  // gets its share, or more when the requests and replies need less than theirs.
  let prose = 0;
  for (const r of rows) prose += r.ask.length + r.answer.length;
  let stepRoom = Math.max(Math.floor(textRoom * TUNE.stepShare), textRoom - prose);
  let stepsUsed = 0;
  for (let i = rows.length - 1; i >= 0 && stepRoom > 60; i--) {
    const r = rows[i]!;
    const all = stepsOf(r.turn, base, open(r.turn));
    if (all.length === 0) continue;
    let k = all.length;
    let cost = 0;
    while (k > 0 && cost + all[k - 1]!.length + 1 <= stepRoom) {
      cost += all[k - 1]!.length + 1;
      k--;
    }
    r.steps = all.slice(k);
    r.stepsCut = k;
    if (k > 0 && r.steps.length > 0) cost += 40;
    stepRoom -= cost;
    stepsUsed += cost;
    if (k > 0) break;
  }
  textRoom = Math.max(0, textRoom - stepsUsed);

  const sum = (xs: readonly number[]): number => xs.reduce((x, y) => x + y, 0);
  const askLens = rows.map((r) => r.ask.length);
  const askW = rows.map((r, i) => Math.max(recency(r.turn.n, last, TUNE.askHalfLife), i === 0 ? 0.7 : 0));
  const ansW = rows.map((r) => recency(r.turn.n, last, TUNE.answerHalfLife));

  let askQuota = Math.floor(textRoom * share);
  let askCaps = shareOut(askLens, askW, askQuota, TUNE.askFloor);
  const ansQuota = textRoom - sum(askCaps);
  // Replies are shown for the newest turns only, as many as can keep a readable length.
  const ansLens = rows.map(() => 0);
  let ansFloors = 0;
  for (let i = rows.length - 1; i >= 0; i--) {
    const len = rows[i]!.answer.length;
    if (len === 0) continue;
    const floor = Math.min(len, TUNE.answerFloor);
    if (ansFloors + floor > ansQuota && ansFloors > 0) break;
    ansFloors += floor;
    ansLens[i] = len;
  }
  const ansCaps = shareOut(ansLens, ansW, ansQuota, TUNE.answerFloor);
  const spare = ansQuota - sum(ansCaps);
  if (spare > 0 && sum(askCaps) < sum(askLens)) {
    askQuota = sum(askCaps) + spare;
    askCaps = shareOut(askLens, askW, askQuota, TUNE.askFloor);
  }

  const out: string[] = [title];
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i]!;
    if (i === 1 && omitted.length > 0) out.push(omitted);
    const head = `[t${r.turn.n}] `;
    const ask = r.ask.length > 0 ? lead(r.ask, askCaps[i]!, TUNE.askHead) : '';
    out.push(ask.length > 0 ? `${head}USER: ${ask}\n` : `${head}(${r.ask.length > 0 ? 'request not shown' : 'no new request'})\n`);
    if (r.did.length > 0) out.push(r.did + '\n');
    if (r.steps.length > 0) {
      if (r.stepsCut > 0) out.push(`(${r.stepsCut} earlier step${r.stepsCut === 1 ? '' : 's'} not shown)\n`);
      for (const st of r.steps) out.push(st + '\n');
    }
    const answer = ansLens[i]! > 0 ? lead(r.answer, ansCaps[i]!, TUNE.answerHead) : '';
    if (answer.length > 0) out.push(`ASSISTANT: ${answer}\n`);
  }
  return out.join('');
}

/**
 * How likely a file is to matter next. Recent touches count most and fade
 * fast; a file the person or the assistant named in their own words stays
 * relevant for longer.
 */
function fileScore(f: FileEntry, last: number, lastOrder: number): number {
  const real = f.read + f.edit + f.write;
  const ops = real + f.search + f.run;
  let touched = f.last > 0 ? recency(f.last, last, TUNE.touchHalfLife) : 0;
  if (real === 0) touched *= f.run > 0 ? TUNE.runWeight : 0.4;
  const changed = f.lastChange > 0 ? TUNE.changeWeight * recency(f.lastChange, last, TUNE.touchHalfLife) : 0;
  const said = f.said > 0 ? TUNE.saidWeight * recency(f.said, last, TUNE.saidHalfLife) : 0;
  const fresh = f.order > 0 ? TUNE.orderWeight / (1 + (lastOrder - f.order) / TUNE.orderHalfLife) : 0;
  // Touched once: probably incidental. Touched again and again: part of the work.
  const often = TUNE.onceWeight + (1 - TUNE.onceWeight) * Math.min(1, (ops - 1) / 3);
  return (touched + changed + fresh) * often + said;
}

/** Files ordered by how likely they are to matter next. */
export function rankFiles(files: readonly FileEntry[], last: number): FileEntry[] {
  let lastOrder = 0;
  for (const f of files) if (f.order > lastOrder) lastOrder = f.order;
  const scored = files.map((f) => ({ f, s: fileScore(f, last, lastOrder) }));
  scored.sort((a, b) => b.s - a.s || b.f.order - a.f.order || (a.f.path < b.f.path ? -1 : a.f.path > b.f.path ? 1 : 0));
  return scored.map((x) => x.f);
}

/** The folder most of the given paths sit under, with its trailing slash; '' when there is none. */
export function commonRoot(paths: readonly string[]): string {
  const abs = paths.filter((p) => p.startsWith('/') || p.startsWith('~/'));
  if (abs.length < 3) return '';
  const counts = new Map<string, number>();
  for (const p of abs) {
    let i = p.indexOf('/', 1);
    while (i !== -1) {
      const pre = p.slice(0, i + 1);
      counts.set(pre, (counts.get(pre) ?? 0) + 1);
      i = p.indexOf('/', i + 1);
    }
  }
  let best = '';
  for (const [pre, c] of counts) {
    if (c >= abs.length * 0.6 && pre.length > best.length && pre.split('/').length >= 4) best = pre;
  }
  return best;
}

function fileLabel(f: FileEntry, root: string): string {
  let s = root.length > 0 && f.path.startsWith(root) && f.path.length > root.length ? f.path.slice(root.length) : f.path;
  const ops: string[] = [];
  if (f.write > 0) ops.push(f.write > 1 ? `w${f.write}` : 'w');
  if (f.edit > 0) ops.push(f.edit > 1 ? `e${f.edit}` : 'e');
  if (f.read > 0) ops.push(f.read > 1 ? `r${f.read}` : 'r');
  if (f.search > 0) ops.push(f.search > 1 ? `s${f.search}` : 's');
  if (f.run > 0) ops.push(f.run > 1 ? `x${f.run}` : 'x');
  s += ` ${ops.join(' ')} @t${f.last}`;
  if (f.symbols.size > 0 && TUNE.fileNames > 0) {
    const top = [...f.symbols.entries()]
      .sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1))
      .slice(0, TUNE.fileNames)
      .map((e) => e[0]);
    s += ` (${top.join(', ')})`;
  }
  return s;
}

function filesText(chosen: readonly FileEntry[], total: number, root: string): string {
  const lines: string[] = [
    '## Files\nw written, e edited, r read, s searched, x used in a command; @ last turn; (names defined)\n',
  ];
  if (root.length > 0) lines.push(`root: ${root}\n`);
  for (const f of chosen) lines.push(fileLabel(f, root) + '\n');
  if (chosen.length < total) lines.push(`(+${total - chosen.length} more files, not listed)\n`);
  return lines.join('');
}

/** The files the conversation touched or named, the ones most likely to matter next first. */
export function renderFiles(ranked: readonly FileEntry[], quota: number, root: string): string {
  if (ranked.length === 0 || quota < 60) return '';
  if (filesText(ranked, ranked.length, root).length <= quota) return filesText(ranked, ranked.length, root);
  let lo = 0;
  let hi = ranked.length;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (filesText(ranked.slice(0, mid), ranked.length, root).length <= quota) lo = mid;
    else hi = mid - 1;
  }
  return lo === 0 ? '' : filesText(ranked.slice(0, lo), ranked.length, root);
}

function takeLines(title: string, lines: readonly string[], quota: number, moreLabel: string): string {
  if (lines.length === 0) return '';
  let used = title.length;
  const out: string[] = [title];
  let n = 0;
  for (const l of lines) {
    if (used + l.length + 1 > quota) break;
    out.push(l + '\n');
    used += l.length + 1;
    n++;
  }
  if (n === 0) return '';
  if (n < lines.length) out.push(`(+${lines.length - n} more ${moreLabel})\n`);
  return out.join('');
}

export function renderCommands(
  commands: readonly CommandEntry[],
  quota: number,
  base: Base = { root: '', cwd: '' },
  dirs: readonly DirEntry[] = [],
): string {
  const from = dirs
    .slice(0, 3)
    .map((d) => `${d.dir}${d.count > 1 ? ` ×${d.count}` : ''}`)
    .join(', ');
  const title = from.length > 0 ? `## Commands\nrun from: ${from}\n` : '## Commands\n';
  const lines = commands.map((c) => {
    const ex = oneLine(stripCd(c.example, base), 120);
    let s = c.head;
    if (c.count > 1) s += ` ×${c.count}`;
    if (c.failed > 0) s += ` (${c.failed} failed)`;
    s += ` @t${c.last}`;
    if (ex !== c.head) s += `: ${ex}`;
    return s;
  });
  return takeLines(title, lines, quota, 'commands');
}

function shownUrl(url: string): string {
  if (url.length <= 150) return url;
  const q = url.search(/[?#]/);
  const bare = q === -1 ? url : url.slice(0, q);
  return bare.length <= 150 ? bare + (q === -1 ? '' : '?…') : bare.slice(0, 149) + '…';
}

export function renderWeb(web: readonly WebEntry[], quota: number): string {
  const lines = web.map((w) => `${shownUrl(w.url)}${w.count > 1 ? ` ×${w.count}` : ''} @t${w.last}`);
  return takeLines('## Web\n', lines, quota, 'addresses');
}

export function renderErrors(errors: readonly ErrorEntry[], quota: number): string {
  // Failures that never came right matter most; a few that did are kept as known pitfalls.
  const open = errors.filter((e) => !e.resolved);
  const lines = [...open, ...errors.filter((e) => e.resolved).slice(0, 3)].map((e) => {
    let s = `@t${e.turn} ${shortTool(e.tool)}`;
    if (e.target.length > 0) s += ` ${e.target.length > 70 ? '…' + e.target.slice(-69) : e.target}`;
    s += `: ${e.line}`;
    if (e.count > 1) s += ` ×${e.count}`;
    if (e.msg >= 0) s += ` [m${e.msg}.${e.block}]`;
    if (e.resolved) s += ' (later succeeded)';
    return s;
  });
  return takeLines('## Errors\n', lines, quota, 'errors');
}

export function renderState(state: readonly StateEntry[], quota: number): string {
  if (state.length === 0 || quota < 80) return '';
  const shown = state.slice(0, 2);
  const title = '## State\n';
  const each = Math.floor((quota - title.length) / shown.length);
  const out: string[] = [title];
  for (const s of shown) {
    const head = `${shortTool(s.tool)} @t${s.turn} [m${s.msg}.${s.block}]${s.later > 0 ? ` (+${s.later} partial update${s.later === 1 ? '' : 's'} after it)` : ''}:\n`;
    out.push(head + clip(squeeze(s.text), Math.max(0, each - head.length - 1)) + '\n');
  }
  return out.join('');
}

/** Code names the conversation used that the rest of the digest does not already show. */
export function renderNames(terms: readonly string[], quota: number, already: string): string {
  if (terms.length === 0 || quota < 40) return '';
  const title = '## Names\n';
  let used = title.length;
  const picked: string[] = [];
  for (const t of terms) {
    if (already.indexOf(t) !== -1) continue;
    if (used + t.length + 2 > quota) break;
    picked.push(t);
    used += t.length + 2;
  }
  return picked.length === 0 ? '' : title + picked.join(', ') + '\n';
}

export interface DigestInput {
  turns: readonly Turn[];
  ledger: Ledger;
  /** Character room for the whole digest. */
  chars: number;
  weights: SectionWeights;
  /** Messages in the archive. */
  covered: number;
  /** Messages kept word for word after the digest. */
  tail: number;
  /** Name of the recall tool, or false to leave the hint out. */
  recallTool: string | false;
  /** Text of an older digest that could not be expanded (no archive was passed). */
  carried: string;
}

export const MARK = '<foldback v="1"';

/** Lay the digest out inside `chars` characters. Sections that need less pass their room on. */
export function renderDigest(d: DigestInput): string {
  const how =
    d.recallTool === false
      ? 'Refs in brackets point at the originals, which are kept outside this conversation: [t12] is a whole turn, [m340] a message, [m340.2] one block.'
      : `Refs in brackets point at the originals: [t12] is a whole turn, [m340] a message, [m340.2] one block. To read one in full, or to search everything that was cut, call the \`${d.recallTool}\` tool.`;
  const header = `${MARK} covered="${d.covered}" tail="${d.tail}">\nDigest of the conversation so far, built by rule from the original messages (no model wrote it). ${how}${d.tail > 0 ? ' The most recent messages follow this digest word for word.' : ''}\n\n`;
  const footer = '</foldback>';
  const w = d.weights;
  const total = w.requests + w.work + w.files + w.commands + w.web + w.errors + w.state + w.terms || 1;
  let room = d.chars - header.length - footer.length;
  if (room < 200) room = 200;

  let carried = '';
  if (d.carried.length > 0) {
    carried = `## Earlier digest\n${clip(d.carried, Math.floor(room * 0.35))}\n\n`;
    room -= carried.length;
  }

  const base = (x: number): number => Math.floor((room * x) / total);
  let carry = 0;
  const give = (x: number): number => base(x) + carry;
  const took = (quota: number, text: string): string => {
    carry = Math.max(0, quota - text.length);
    return text;
  };

  let q = give(w.state);
  const state = took(q, renderState(d.ledger.state, q));
  q = give(w.errors);
  const errors = took(q, renderErrors(d.ledger.errors, q));
  const ranked = rankFiles(d.ledger.files, d.ledger.lastTurn);
  const root = commonRoot(ranked.slice(0, 60).map((f) => f.path));
  q = give(w.commands);
  const rel: Base = { root, cwd: d.ledger.dirs[0]?.dir ?? '' };
  const commands = took(q, renderCommands(d.ledger.commands, q, rel, d.ledger.dirs));
  q = give(w.web);
  const web = took(q, renderWeb(d.ledger.web, q));
  q = give(w.files);
  let files = took(q, renderFiles(ranked, q, root));

  const namesBase = base(w.terms);
  let spent = state.length + errors.length + commands.length + web.length + files.length;
  const timeline = renderTimeline(d.turns, room - spent - namesBase, w, rel);
  // Room the timeline did not need goes to the names first, then to a longer file list.
  const namesRoom = Math.min(room - spent - timeline.length, Math.max(namesBase, Math.floor(room * 0.25)));
  let names = renderNames(d.ledger.terms, namesRoom, timeline + files + commands + web + errors + state);
  const over = room - spent - timeline.length - names.length;
  if (over > 200) {
    files = renderFiles(ranked, q + over, root);
    names = renderNames(d.ledger.terms, namesRoom, timeline + files + commands + web + errors + state);
  }

  const parts = [timeline, files, commands, web, errors, state, names].filter((s) => s.length > 0);
  return header + carried + parts.join('\n') + footer;
}
