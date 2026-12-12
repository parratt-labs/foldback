import { defaultHumanText, normalize } from './normalize.js';
import { MARK, clip, shareOut } from './render.js';
import { buildTurns } from './turns.js';
import type { Turn } from './turns.js';
import type { Archive, Block, Format, Msg, RecallRequest } from './types.js';

export interface View {
  msgs: Msg[];
  turns?: Turn[];
}

const views = new WeakMap<Archive, View>();

export function view(archive: Archive): View {
  let v = views.get(archive);
  if (v === undefined || v.msgs.length !== archive.messages.length) {
    v = { msgs: normalize(archive.messages, archive.format) };
    views.set(archive, v);
  }
  return v;
}

export function label(m: Msg, b: Block): string {
  switch (b.kind) {
    case 'text':
      return m.role === 'user' ? 'USER' : m.role === 'assistant' ? 'ASSISTANT' : 'SYSTEM';
    case 'thinking':
      return 'thinking';
    case 'call':
      return `call ${b.name ?? 'tool'}`;
    case 'result':
      return `result${b.name !== undefined ? ` of ${b.name}` : ''}${b.error === true ? ' (failed)' : ''}`;
    case 'media':
      return 'media';
    default:
      return 'other';
  }
}

interface Piece {
  mi: number;
  bi: number;
  m: Msg;
  b: Block;
}

function renderPieces(title: string, pieces: readonly Piece[], maxChars: number): string {
  const shown = pieces.filter((p) => p.b.text.length > 0);
  const heads = shown.map((p) => `[m${p.mi}.${p.bi}] ${label(p.m, p.b)}${p.b.text.length > 400 ? ` (${p.b.text.length} chars)` : ''}: `);
  let overhead = title.length + 1;
  for (const h of heads) overhead += h.length + 1;
  const caps = shareOut(
    shown.map((p) => p.b.text.length),
    shown.map(() => 1),
    Math.max(0, maxChars - overhead),
    120,
  );
  const out: string[] = [title];
  for (let i = 0; i < shown.length; i++) {
    const p = shown[i]!;
    out.push(heads[i]! + clip(p.b.text, caps[i]!, `m${p.mi}.${p.bi}`));
  }
  return out.join('\n');
}

/** How far around a rare word the search looks for the other words of the query. */
const NEAR = 300;

function search(v: View, query: string, maxChars: number): string {
  const q = query.toLowerCase().trim();
  const terms = [...new Set(q.split(/[\s,;:!?"'`()[\]{}<>]+/).filter((t) => t.length >= 2))];
  if (terms.length === 0) return 'Give a search query of at least two characters.';
  const blocks: { mi: number; bi: number; lower: string }[] = [];
  for (const m of v.msgs) {
    if (m.role === 'system') continue;
    for (let bi = 0; bi < m.blocks.length; bi++) {
      const b = m.blocks[bi]!;
      if (b.text.length === 0 || b.kind === 'thinking') continue;
      if (b.kind === 'text' && b.text.startsWith(MARK)) continue;
      blocks.push({ mi: m.index, bi, lower: b.text.toLowerCase() });
    }
  }
  // A word found in every block says nothing about where to look; a rare one says a lot.
  const firsts = blocks.map((b) => terms.map((t) => b.lower.indexOf(t)));
  const weight = terms.map((_, ti) => {
    let df = 0;
    for (const f of firsts) if (f[ti] !== -1) df++;
    return df === 0 ? 0 : Math.log(1 + blocks.length / df);
  });
  const order = terms.map((_, ti) => ti).sort((x, y) => weight[y]! - weight[x]!);
  const hits: { score: number; mi: number; bi: number; pos: number }[] = [];
  for (let k = 0; k < blocks.length; k++) {
    const f = firsts[k]!;
    const { lower } = blocks[k]!;
    let whole = 0;
    for (let ti = 0; ti < terms.length; ti++) if (f[ti] !== -1) whole += weight[ti]!;
    if (whole === 0) continue;
    // The best passage: around an occurrence of one of the two rarest words found, the other words close by.
    let best = 0;
    let pos = -1;
    let tried = 0;
    for (const ti of order) {
      if (f[ti] === -1) continue;
      if (++tried > 2) break;
      let p = f[ti]!;
      for (let n = 0; p !== -1 && n < 8; n++) {
        const near = lower.slice(Math.max(0, p - NEAR), p + NEAR);
        let sum = 0;
        for (let tj = 0; tj < terms.length; tj++) if (f[tj] !== -1 && near.includes(terms[tj]!)) sum += weight[tj]!;
        if (sum > best) {
          best = sum;
          pos = p;
        }
        p = lower.indexOf(terms[ti]!, p + terms[ti]!.length);
      }
    }
    const phrase = terms.length > 1 ? lower.indexOf(q) : -1;
    if (phrase !== -1) pos = phrase;
    hits.push({ score: best + 0.25 * whole + (phrase !== -1 ? 2 * whole : 0), mi: blocks[k]!.mi, bi: blocks[k]!.bi, pos });
  }
  if (hits.length === 0) return `Nothing in the archive matches "${query}".`;
  hits.sort((x, y) => y.score - x.score || y.mi - x.mi || y.bi - x.bi);
  const top = hits.slice(0, 5);
  const each = Math.max(160, Math.floor((maxChars - 80) / top.length) - 60);
  const out: string[] = [`${hits.length} block${hits.length === 1 ? '' : 's'} match "${query}". Best ${top.length}:`];
  for (const h of top) {
    const m = v.msgs[h.mi]!;
    const b = m.blocks[h.bi]!;
    const start = Math.max(0, h.pos - Math.floor(each * 0.3));
    const end = Math.min(b.text.length, start + each);
    out.push(
      `[m${h.mi}.${h.bi}] ${label(m, b)} (${b.text.length} chars):\n${start > 0 ? '…' : ''}${b.text.slice(start, end)}${end < b.text.length ? '…' : ''}`,
    );
  }
  return out.join('\n');
}

/**
 * Read back what compaction cut. Give a ref from the digest (`t12`, `m340`,
 * `m340.2`) or a search query. Returns plain text for the model to read.
 */
export function recall(
  archive: Archive,
  request: RecallRequest & { max_chars?: number },
  options: { humanText?: (text: string) => string } = {},
): string {
  const maxChars = Math.max(200, Math.floor(request.maxChars ?? request.max_chars ?? 6000));
  const offset = Math.max(0, Math.floor(request.offset ?? 0));
  const v = view(archive);

  if (typeof request.ref === 'string' && request.ref.trim().length > 0) {
    const mm = /^\[?\s*([tm])(\d+)(?:\.(\d+))?\s*\]?$/i.exec(request.ref.trim());
    if (mm === null) return `"${request.ref}" is not a ref. Refs look like t12, m340 or m340.2.`;
    const kind = mm[1]!.toLowerCase();
    const a = Number(mm[2]);
    if (kind === 't') {
      if (v.turns === undefined) {
        let head = 0;
        while (head < v.msgs.length && v.msgs[head]!.role === 'system') head++;
        const base = options.humanText ?? defaultHumanText;
        v.turns = buildTurns(v.msgs, head, v.msgs.length, (t) => (t.startsWith(MARK) ? '' : base(t)));
      }
      const turn = v.turns[a - 1];
      if (turn === undefined) return `There is no turn t${a}. The archive has ${v.turns.length} turns.`;
      const pieces: Piece[] = [];
      for (let mi = turn.start; mi < turn.end; mi++) {
        const m = v.msgs[mi]!;
        for (let bi = 0; bi < m.blocks.length; bi++) {
          const b = m.blocks[bi]!;
          if (b.kind !== 'thinking') pieces.push({ mi, bi, m, b });
        }
      }
      return renderPieces(`[t${a}] messages ${turn.start}-${turn.end - 1}`, pieces, maxChars);
    }
    const m = v.msgs[a];
    if (m === undefined) return `There is no message m${a}. The archive has ${v.msgs.length} messages.`;
    if (mm[3] === undefined) {
      const pieces = m.blocks.map((b, bi) => ({ mi: a, bi, m, b }));
      return renderPieces(`[m${a}] ${m.role}`, pieces, maxChars);
    }
    const bi = Number(mm[3]);
    const b = m.blocks[bi];
    if (b === undefined) return `Message m${a} has no block ${bi}. It has ${m.blocks.length}.`;
    const end = Math.min(b.text.length, offset + maxChars);
    const part = offset > 0 || end < b.text.length ? `, showing ${offset}-${end}` : '';
    const next = end < b.text.length ? `. For the rest, ask again with offset ${end}` : '';
    return `[m${a}.${bi}] ${label(m, b)}, ${b.text.length} chars${part}${next}\n${b.text.slice(offset, end)}`;
  }

  if (typeof request.query === 'string' && request.query.trim().length > 0) {
    return search(v, request.query, maxChars);
  }
  return 'Give a ref from the digest (t12, m340 or m340.2) or a search query.';
}

export const DESCRIPTION =
  'Read back earlier parts of this conversation that were folded out of view. Nothing was deleted: every earlier message, tool call and tool output is kept word for word, and this tool returns it. ' +
  'Call it whenever you need an exact detail from earlier that you cannot see (file contents, command output, error text, names, numbers), instead of saying it is missing or guessing. ' +
  'Pass `ref` with a ref from the digest or brief (t12 for a whole turn, m340 for a message, m340.2 for one block) to read the original, or `query` to search everything that was folded away. Use `offset` to continue reading a long block.';

export const SCHEMA = {
  type: 'object',
  properties: {
    ref: { type: 'string', description: 'A ref from the digest: t12, m340 or m340.2.' },
    query: { type: 'string', description: 'Words to search the cut content for. A few distinctive ones work best: a file name, a function name, part of an error message.' },
    offset: { type: 'integer', description: 'Characters to skip when continuing a long block.' },
    max_chars: { type: 'integer', description: 'Longest reply in characters. Default 6000.' },
  },
} as const;

/**
 * The tool definition to hand your model so it can call `recall`. Answer its
 * calls with `recall(archive, input)`. With the Vercel AI SDK, LangChain.js or
 * the OpenAI Agents SDK, use the tool their foldback adapter gives you instead.
 */
export function recallTool(format: Format = 'anthropic', name = 'recall'): Record<string, unknown> {
  if (format === 'openai') {
    return { type: 'function', function: { name, description: DESCRIPTION, parameters: SCHEMA } };
  }
  if (format === 'responses') {
    return { type: 'function', name, description: DESCRIPTION, parameters: SCHEMA, strict: false };
  }
  if (format === 'ai-sdk') return { name, description: DESCRIPTION, parameters: SCHEMA };
  return { name, description: DESCRIPTION, input_schema: SCHEMA };
}
