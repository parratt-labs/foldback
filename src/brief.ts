/**
 * A brief for one new message: the lines of the archived conversation that
 * match what the message is about, picked by rule and quoted word for word.
 *
 * A summary is written before anyone knows what will be asked next. This is
 * built after, in milliseconds, so it can be made again for every message.
 * Put it in front of the new message; nothing earlier in the prompt changes,
 * so a cached prefix stays valid.
 */
import { inputStrings } from './ledger.js';
import { wordsOf } from './lines.js';
import { detectFormat, normalize } from './normalize.js';
import { label, view } from './recall.js';
import { MARK } from './render.js';
import { estimateTokens } from './tokens.js';
import type { Archive } from './types.js';

export interface BriefOptions {
  /** Most tokens the brief may take. Default 600. */
  maxTokens?: number;
  /** Token counter, when you have a real one. Default: characters / 4. */
  countTokens?: (text: string) => number;
  /**
   * What the model can already see: the compacted messages, or their text.
   * Lines found there are not repeated.
   */
  visible?: string | readonly unknown[];
  /** Name of the recall tool to mention, or false to leave the hint out. Default 'recall'. */
  recallToolName?: string | false;
  /**
   * What the lines were matched against, as the opening line names it.
   * Default 'the message below': the brief normally goes in front of a message.
   */
  against?: string;
}

interface Line {
  mi: number;
  bi: number;
  /** Position of the line among the lines of its block. */
  at: number;
  text: string;
}

interface Index {
  messages: number;
  lines: Line[];
  /** word -> the lines that hold it */
  post: Map<string, number[]>;
}

/** Settings of the brief, fixed in a release; the benchmark can override them. */
export const BRIEF = {
  /** Lines of one block that are indexed: this many from its top, this many from its end. */
  blockHead: 400,
  blockTail: 200,
  /** Longest line kept whole; a longer one is indexed in pieces of this size. */
  lineMax: 320,
  /** How much a word of the message still counts once a chosen line has it. */
  again: 0.85,
  /** A line must reach this share of the best line's score to be quoted. */
  floor: 0.02,
  /** 1: match words by their stem (renamed, renames, renaming all match rename). 0: exact words only. */
  stem: 1,
  /** A word found in more than this share of all lines says too little to search by. */
  common: 0.12,
};

/**
 * The stem of a plain word: its common endings taken off, so that the forms
 * of one word match each other. Words with digits or underscores are names
 * and are left exactly as they are.
 */
export function stem(w: string): string {
  if (w.length < 5 || /[\d_]/.test(w)) return w;
  let s = w;
  if (s.endsWith('ies')) s = s.slice(0, -3) + 'y';
  else if (s.endsWith('ing') && s.length >= 6) s = s.slice(0, -3);
  else if (s.endsWith('ed') && s.length >= 5) s = s.slice(0, -2);
  else if (s.endsWith('es') && s.length >= 5) s = s.slice(0, -2);
  else if (s.endsWith('s') && !s.endsWith('ss')) s = s.slice(0, -1);
  else if (s.endsWith('ly') && s.length >= 6) s = s.slice(0, -2);
  if (s.length >= 4 && s.endsWith('e')) s = s.slice(0, -1);
  // running -> runn -> run
  if (s.length >= 4 && s[s.length - 1] === s[s.length - 2] && !/[aeiouls]/.test(s[s.length - 1]!)) s = s.slice(0, -1);
  return s;
}

const termsOf = (text: string, cap: number): string[] => {
  const ws = wordsOf(text, cap);
  if (BRIEF.stem !== 1) return ws;
  const out: string[] = [];
  for (const w of ws) {
    const t = stem(w);
    if (out.indexOf(t) === -1) out.push(t);
  }
  return out;
};

/** A brief put in front of an earlier message is not part of what was said: it is taken out before anything is read. */
const BRIEF_BLOCK = /<foldback-brief>[\s\S]*?<\/foldback-brief>\s*/g;
export const stripBrief = (text: string): string => (text.indexOf('<foldback-brief>') === -1 ? text : text.replace(BRIEF_BLOCK, ''));

const indexes = new WeakMap<Archive, Index>();

function buildIndex(archive: Archive): Index {
  const v = view(archive);
  const lines: Line[] = [];
  const post = new Map<string, number[]>();
  const add = (mi: number, bi: number, at: number, text: string): void => {
    const id = lines.length;
    lines.push({ mi, bi, at, text });
    for (const w of termsOf(text, 60)) {
      const list = post.get(w);
      if (list === undefined) post.set(w, [id]);
      else list.push(id);
    }
  };
  for (const m of v.msgs) {
    if (m.role === 'system') continue;
    for (let bi = 0; bi < m.blocks.length; bi++) {
      const b = m.blocks[bi]!;
      if (b.kind === 'thinking' || b.kind === 'media' || b.text.length === 0) continue;
      if (b.kind === 'text' && b.text.startsWith(MARK)) continue;
      // a call is read through the strings it carries, not through its JSON
      const text = b.kind === 'call' ? inputStrings(b.input).join('\n') : b.kind === 'text' ? stripBrief(b.text) : b.text;
      const raw = text.split('\n');
      const skipFrom = raw.length > BRIEF.blockHead + BRIEF.blockTail ? BRIEF.blockHead : raw.length;
      const skipTo = raw.length > BRIEF.blockHead + BRIEF.blockTail ? raw.length - BRIEF.blockTail : raw.length;
      let at = 0;
      for (let li = 0; li < raw.length; li++) {
        if (li >= skipFrom && li < skipTo) continue;
        const l = raw[li]!.replace(/\s+/g, ' ').trim();
        if (l.length < 3) continue;
        if (l.length <= BRIEF.lineMax) add(m.index, bi, at++, l);
        else for (let s = 0; s < l.length && s < BRIEF.lineMax * 12; s += BRIEF.lineMax) add(m.index, bi, at++, l.slice(s, s + BRIEF.lineMax));
      }
    }
  }
  return { messages: archive.messages.length, lines, post };
}

function indexOf(archive: Archive): Index {
  let ix = indexes.get(archive);
  if (ix === undefined || ix.messages !== archive.messages.length) {
    ix = buildIndex(archive);
    indexes.set(archive, ix);
  }
  return ix;
}

function visibleText(visible: BriefOptions['visible']): string {
  if (visible === undefined) return '';
  if (typeof visible === 'string') return visible.toLowerCase().replace(/\s+/g, ' ');
  const parts: string[] = [];
  for (const m of normalize(visible, detectFormat(visible))) for (const b of m.blocks) if (b.text.length > 0) parts.push(b.text);
  return parts.join('\n').toLowerCase().replace(/\s+/g, ' ');
}

/**
 * The lines of the archive that match `message`, as a block of text to put in
 * front of it. '' when nothing in the archive matches well enough.
 */
export function rebrief(archive: Archive, message: string, options: BriefOptions = {}): string {
  const count = options.countTokens ?? estimateTokens;
  const maxTokens = Math.max(40, Math.floor(options.maxTokens ?? 600));
  const ix = indexOf(archive);
  const n = ix.lines.length;
  if (n === 0) return '';
  const terms = termsOf(stripBrief(message), 80);
  if (terms.length === 0) return '';

  // what each word of the message is worth: rare in the conversation counts for more
  const weight: number[] = [];
  const lists: number[][] = [];
  for (const t of terms) {
    const list = ix.post.get(t);
    if (list === undefined || list.length > Math.max(8, n * BRIEF.common)) continue;
    lists.push(list);
    weight.push(Math.log(1 + n / list.length) * (/\d|_/.test(t) ? 1.5 : 1));
  }
  if (lists.length === 0) return '';
  const hits = new Map<number, number[]>();
  for (let j = 0; j < lists.length; j++) {
    for (const id of lists[j]!) {
      const h = hits.get(id);
      if (h === undefined) hits.set(id, [j]);
      else h.push(j);
    }
  }
  const raw = (js: readonly number[]): number => {
    let s = 0;
    for (const j of js) s += weight[j]!;
    return s;
  };
  // the best few hundred lines by plain score; a later line wins a tie, since it holds the newer state
  let cands = [...hits.entries()].map(([id, js]) => ({ id, js, score: raw(js) * (1 + 0.1 * (id / n)) }));
  cands.sort((a, b) => b.score - a.score || b.id - a.id);
  cands = cands.slice(0, 300);
  const best = cands[0]!.score;
  const seen = visibleText(options.visible);

  const tool = options.recallToolName === undefined ? 'recall' : options.recallToolName;
  const header =
    `<foldback-brief>\nLines from earlier in this conversation that match ${options.against ?? 'the message below'}, found by rule and quoted word for word` +
    (tool === false ? '.' : ` ([m12.3] is the original; \`${tool}\` reads it in full).`) +
    '\n';
  const footer = '</foldback-brief>';
  let room = maxTokens * 4 - header.length - footer.length;
  const covered = new Float64Array(lists.length).fill(1);
  const chosen: number[] = [];
  const taken = new Set<number>();
  while (cands.length > 0 && room > 40) {
    let top = -1;
    let topGain = 0;
    for (let i = 0; i < cands.length; i++) {
      const c = cands[i]!;
      let g = 0;
      for (const j of c.js) g += weight[j]! * covered[j]!;
      g *= 1 + 0.1 * (c.id / n);
      if (g > topGain) {
        topGain = g;
        top = i;
      }
    }
    if (top === -1 || topGain < best * BRIEF.floor) break;
    const c = cands[top]!;
    cands.splice(top, 1);
    const line = ix.lines[c.id]!;
    const cost = line.text.length + 16;
    if (cost > room) continue;
    if (seen.length > 0 && seen.indexOf(line.text.slice(0, 120).toLowerCase()) !== -1) {
      // already in front of the model: its words are covered, the line is not repeated
      for (const j of c.js) covered[j] *= BRIEF.again;
      continue;
    }
    chosen.push(c.id);
    taken.add(c.id);
    room -= cost;
    for (const j of c.js) covered[j] *= BRIEF.again;
    // a short line, or one that introduces what follows, is quoted with the line after it
    const next = ix.lines[c.id + 1];
    if (
      next !== undefined && next.mi === line.mi && next.bi === line.bi && !taken.has(c.id + 1) &&
      (line.text.length < 60 || line.text.endsWith(':')) && next.text.length + 16 <= room
    ) {
      chosen.push(c.id + 1);
      taken.add(c.id + 1);
      room -= next.text.length + 16;
    }
  }
  if (chosen.length === 0) return '';
  chosen.sort((a, b) => a - b);
  const v = view(archive);
  const out: string[] = [header];
  let last = '';
  for (const id of chosen) {
    const l = ix.lines[id]!;
    const ref = `m${l.mi}.${l.bi}`;
    if (ref !== last) {
      const m = v.msgs[l.mi]!;
      out.push(`[${ref}] ${label(m, m.blocks[l.bi]!)}:\n`);
      last = ref;
    }
    out.push(`  ${l.text}\n`);
  }
  let text = out.join('') + footer;
  // a custom counter may read the text as longer than characters / 4: drop lines from the end until it fits
  while (count(text) > maxTokens && out.length > 3) {
    out.pop();
    text = out.join('') + footer;
  }
  return text;
}
