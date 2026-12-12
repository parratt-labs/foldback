import { recency } from './ledger.js';
import type { CommandEntry, DirEntry, ErrorEntry, FileEntry, Ledger, StateEntry, WebEntry } from './ledger.js';
import { buildLines, oneLine, shortTool, stripCd } from './lines.js';
import type { Base, Lines } from './lines.js';
import { fill, worth } from './select.js';
import type { Turn } from './turns.js';
import type { SectionWeights } from './types.js';
import { LINE_WEIGHTS } from './weights.js';
import type { LineWeights } from './weights.js';

export const DEFAULT_WEIGHTS: SectionWeights = {
  timeline: 0.74,
  files: 0.1,
  commands: 0.02,
  web: 0.02,
  errors: 0.03,
  state: 0.05,
  names: 0.04,
};

/**
 * Internal constants, fixed in a release. They were set on a tuning set of
 * recorded conversations (see bench/); the benchmark can override them.
 */
export const TUNE = {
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

const MARKS = { ask: '  | ', note: '  ~ ', call: '  > ', reply: '  = ' } as const;

const LEGEND =
  '## Timeline\nOne block per request, oldest first, in the original words. Under a request: `|` more of what the person wrote, `>` a tool call (→ the telling line of what came back, ✗ it failed), `~` a working note of the assistant, `=` its closing reply. Lines were picked by rule; what is missing is in the originals.\n';

/** The chosen lines, grouped under the request each belongs to, in the order they happened. */
export function renderTimeline(turns: readonly Turn[], lines: Lines, chosen: Uint8Array): string {
  const { units, heads } = lines;
  const out: string[] = [];
  let i = 0;
  while (i < units.length) {
    const ti = units[i]!.ti;
    let j = i;
    const rest: number[] = [];
    const h = heads[ti]!;
    for (; j < units.length && units[j]!.ti === ti; j++) if (chosen[j] === 1 && j !== h) rest.push(j);
    if (rest.length > 0 || (h !== -1 && chosen[h] === 1)) {
      const n = turns[ti]!.n;
      out.push(h !== -1 ? `[t${n}] USER: ${units[h]!.text}\n` : `[t${n}] (no new request)\n`);
      rest.sort((a, b) => {
        const x = units[a]!;
        const y = units[b]!;
        return x.msg - y.msg || x.block - y.block || x.line - y.line;
      });
      for (const k of rest) {
        const u = units[k]!;
        out.push((u.later ? '  USER: ' : MARKS[u.group]) + u.text + '\n');
      }
    }
    i = j;
  }
  return out.length === 0 ? '' : LEGEND + out.join('');
}

/** What the digest is laid out from. Built once for a conversation, then rendered at whatever size fits. */
export interface Prepared {
  ranked: FileEntry[];
  base: Base;
  lines: Lines;
  value: Float64Array;
}

export function prepare(turns: readonly Turn[], ledger: Ledger, lineWeights: LineWeights = LINE_WEIGHTS): Prepared {
  const ranked = rankFiles(ledger.files, ledger.lastTurn);
  const root = commonRoot(ranked.slice(0, 60).map((f) => f.path));
  const base: Base = { root, cwd: ledger.dirs[0]?.dir ?? '' };
  const lines = buildLines(turns, base);
  return { ranked, base, lines, value: worth(lines, lineWeights) };
}

export interface DigestInput {
  turns: readonly Turn[];
  ledger: Ledger;
  prepared: Prepared;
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
  const total = w.timeline + w.files + w.commands + w.web + w.errors + w.state + w.names || 1;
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
  const p = d.prepared;

  let q = give(w.state);
  const state = took(q, renderState(d.ledger.state, q));
  q = give(w.errors);
  const errors = took(q, renderErrors(d.ledger.errors, q));
  q = give(w.commands);
  const commands = took(q, renderCommands(d.ledger.commands, q, p.base, d.ledger.dirs));
  q = give(w.web);
  const web = took(q, renderWeb(d.ledger.web, q));
  q = give(w.files);
  let files = took(q, renderFiles(p.ranked, q, p.base.root));

  // The timeline takes what the lists left. Each section is followed by a blank line.
  const spent = state.length + errors.length + commands.length + web.length + files.length;
  const namesBase = base(w.names);
  const lineRoom = room - spent - namesBase - LEGEND.length - 8;
  const timeline = lineRoom > 0 ? renderTimeline(d.turns, p.lines, fill(p.lines, p.value, lineRoom).chosen) : '';
  // Room the timeline did not need goes to the names first, then to a longer file list.
  const namesRoom = Math.min(room - spent - timeline.length - 8, Math.max(namesBase, Math.floor(room * 0.25)));
  let names = renderNames(d.ledger.terms, namesRoom, timeline + files + commands + web + errors + state);
  const over = room - spent - timeline.length - names.length - 8;
  if (over > 200) {
    files = renderFiles(p.ranked, q + over, p.base.root);
    names = renderNames(d.ledger.terms, namesRoom, timeline + files + commands + web + errors + state);
  }

  const parts = [timeline, files, commands, web, errors, state, names].filter((s) => s.length > 0);
  return header + carried + parts.join('\n') + footer;
}
