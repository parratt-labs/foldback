import { buildLedger } from './ledger.js';
import { defaultHumanText, detectFormat, isObj, normalize } from './normalize.js';
import { DEFAULT_WEIGHTS, MARK, TUNE, clip, prepare, renderDigest } from './render.js';
import { stripBrief } from './brief.js';
import { estimateTokens } from './tokens.js';
import { buildTurns } from './turns.js';
import { buildWork } from './work.js';
import type { Archive, CompactOptions, CompactResult, Format, Msg, SectionWeights } from './types.js';

const DEFAULT_STATE_TOOLS = /todo|plan|checklist/i;
/** What one image, document or audio clip is assumed to cost. */
const MEDIA_TOKENS = 1000;

interface Found {
  index: number;
  covered: number;
  tail: number;
  text: string;
}

function firstText(m: unknown): string {
  if (!isObj(m)) return '';
  const c = m.content;
  if (typeof c === 'string') return c;
  if (Array.isArray(c) && isObj(c[0]) && typeof c[0].text === 'string') return c[0].text;
  return '';
}

/** Find the digest a previous `compact` call left in the conversation. */
function findDigest(messages: readonly unknown[]): Found | undefined {
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i];
    if (!isObj(m) || m.role !== 'user') continue;
    const text = firstText(m);
    if (!text.startsWith(MARK)) continue;
    const mm = /^<foldback v="1" covered="(\d+)" tail="(\d+)">/.exec(text);
    if (mm !== null) return { index: i, covered: Number(mm[1]), tail: Number(mm[2]), text };
  }
  return undefined;
}

function digestBody(text: string): string {
  const nl = text.indexOf('\n');
  let body = nl === -1 ? '' : text.slice(nl + 1);
  if (body.endsWith('</foldback>')) body = body.slice(0, -'</foldback>'.length);
  return body.trim();
}

function shrinkValue(v: unknown, cap: number, ref: string | undefined): unknown {
  if (typeof v === 'string') return v.length > cap ? clip(v, cap, ref) : v;
  if (Array.isArray(v)) return v.map((x) => shrinkValue(x, cap, ref));
  if (isObj(v)) {
    const o: Record<string, unknown> = {};
    for (const k of Object.keys(v)) o[k] = shrinkValue(v[k], cap, ref);
    return o;
  }
  return v;
}

type Obj = Record<string, unknown>;
/** The ref of a block of the message being clipped; undefined when the digest carries no refs. */
type Ref = (bi: number) => string | undefined;

/** Clip the text parts of a content value: a string, or a list of parts whose blocks line up with it. */
function shrinkContent(raw: Obj, m: Msg, textCap: number, ref: Ref): Obj {
  const content = raw.content;
  if (typeof content === 'string') {
    return content.length > textCap ? { ...raw, content: clip(content, textCap, ref(0)) } : raw;
  }
  if (!Array.isArray(content)) return raw;
  return {
    ...raw,
    content: content.map((b: unknown, bi: number) => {
      const nb = m.blocks[bi];
      if (isObj(b) && nb?.kind === 'text' && nb.text.length > textCap && typeof b.text === 'string') {
        return { ...b, text: clip(b.text, textCap, ref(bi)) };
      }
      return b;
    }),
  };
}

/** A string clipped, or a structure with its long strings clipped. */
const shrinkAny = (v: unknown, cap: number, ref: string | undefined): unknown =>
  typeof v === 'string' ? clip(v, cap, ref) : shrinkValue(v, cap, ref);

/** One OpenAI Responses or Agents SDK item. */
function shrinkResponses(raw: Obj, m: Msg, blockCap: number, textCap: number, ref: Ref): unknown {
  const t = typeof raw.type === 'string' ? raw.type : 'message';
  if (t === 'message') return shrinkContent(raw, m, textCap, ref);
  const copy: Obj = { ...raw };
  m.blocks.forEach((b, bi) => {
    if (b.text.length <= blockCap) return;
    if (b.kind === 'result') {
      for (const key of ['output', 'outputs', 'results']) {
        if (raw[key] != null) copy[key] = shrinkAny(raw[key], blockCap, ref(bi));
      }
    } else if (b.kind === 'call') {
      if (typeof raw.arguments === 'string') {
        copy.arguments =
          isObj(b.input) || Array.isArray(b.input)
            ? JSON.stringify(shrinkValue(b.input, blockCap >> 1, ref(bi)))
            : clip(raw.arguments, blockCap, ref(bi));
      }
      for (const key of ['input', 'action', 'operation', 'code']) {
        if (raw[key] != null) copy[key] = shrinkAny(raw[key], blockCap >> 1, ref(bi));
      }
    }
  });
  return copy;
}

/** A Vercel AI SDK tool output, clipped. JSON is turned into text so it really gets shorter. */
function shrinkAiOutput(o: unknown, cap: number, ref: string | undefined): unknown {
  if (!isObj(o) || typeof o.type !== 'string') return shrinkAny(o, cap, ref);
  switch (o.type) {
    case 'text':
    case 'error-text':
      return typeof o.value === 'string' ? { ...o, value: clip(o.value, cap, ref) } : o;
    case 'json':
      return { type: 'text', value: clip(JSON.stringify(o.value) ?? '', cap, ref) };
    case 'error-json':
      return { type: 'error-text', value: clip(JSON.stringify(o.value) ?? '', cap, ref) };
    case 'content':
      if (!Array.isArray(o.value)) return o;
      return {
        ...o,
        value: o.value.map((v: unknown) => (isObj(v) && typeof v.text === 'string' ? { ...v, text: clip(v.text, cap, ref) } : v)),
      };
    default:
      return o;
  }
}

/** One Vercel AI SDK model message. */
function shrinkAiSdk(raw: Obj, m: Msg, blockCap: number, textCap: number, ref: Ref): unknown {
  const content = raw.content;
  if (!Array.isArray(content)) return shrinkContent(raw, m, textCap, ref);
  return {
    ...raw,
    content: content.map((p: unknown, bi: number) => {
      const nb = m.blocks[bi];
      if (!isObj(p) || nb === undefined) return p;
      if (nb.kind === 'text' && nb.text.length > textCap && typeof p.text === 'string') {
        return { ...p, text: clip(p.text, textCap, ref(bi)) };
      }
      if (nb.kind === 'call' && nb.text.length > blockCap) {
        const key = 'input' in p ? 'input' : 'args';
        return { ...p, [key]: shrinkAny(p[key], blockCap >> 1, ref(bi)) };
      }
      if (nb.kind === 'result' && nb.text.length > blockCap) {
        const key = 'output' in p ? 'output' : 'result';
        return { ...p, [key]: shrinkAiOutput(p[key], blockCap, ref(bi)) };
      }
      return p;
    }),
  };
}

/**
 * A copy of a kept message with oversized tool inputs, tool results and texts
 * clipped. Messages with nothing oversized are returned as they are, and
 * thinking blocks are never touched.
 */
function shrinkMessage(raw: unknown, m: Msg, blockCap: number, textCap: number, format: Format, refs = true): unknown {
  let over = false;
  for (const b of m.blocks) {
    if ((b.kind === 'call' || b.kind === 'result') && b.text.length > blockCap) over = true;
    else if (b.kind === 'text' && b.text.length > textCap) over = true;
    if (over) break;
  }
  if (!over || !isObj(raw)) return raw;
  const ref: Ref = (bi) => (refs ? `m${m.index}.${bi}` : undefined);
  if (format === 'responses') return shrinkResponses(raw, m, blockCap, textCap, ref);
  if (format === 'ai-sdk') return shrinkAiSdk(raw, m, blockCap, textCap, ref);
  if (m.role === 'tool') return { ...raw, content: clip(m.blocks[0]!.text, blockCap, ref(0)) };

  const copy: Record<string, unknown> = { ...raw };
  const content = raw.content;
  if (typeof content === 'string') {
    if (content.length > textCap) copy.content = clip(content, textCap, ref(0));
  } else if (Array.isArray(content)) {
    copy.content = content.map((b: unknown, bi: number) => {
      const nb = m.blocks[bi];
      if (!isObj(b) || nb === undefined) return b;
      if (nb.kind === 'result' && nb.text.length > blockCap) {
        return { ...b, content: clip(nb.text, blockCap, ref(bi)) };
      }
      if (nb.kind === 'call' && nb.text.length > blockCap) {
        return { ...b, input: shrinkValue(b.input, blockCap >> 1, ref(bi)) };
      }
      if (nb.kind === 'text' && nb.text.length > textCap && typeof b.text === 'string') {
        return { ...b, text: clip(b.text, textCap, ref(bi)) };
      }
      return b;
    });
  }
  if (Array.isArray(raw.tool_calls)) {
    const first = m.blocks.length - raw.tool_calls.length - (isObj(raw.function_call) ? 1 : 0);
    copy.tool_calls = raw.tool_calls.map((tc: unknown, k: number) => {
      const nb = m.blocks[first + k];
      if (!isObj(tc) || !isObj(tc.function) || nb === undefined || nb.kind !== 'call') return tc;
      if (nb.text.length <= blockCap || !isObj(nb.input)) return tc;
      const args = JSON.stringify(shrinkValue(nb.input, blockCap >> 1, ref(first + k)));
      return { ...tc, function: { ...tc.function, arguments: args } };
    });
  }
  return copy;
}

function tailCost(m: Msg, blockCap: number, textCap: number): number {
  let c = 8;
  for (const b of m.blocks) {
    if (b.kind === 'call' || b.kind === 'result') c += Math.min(b.text.length, blockCap);
    else if (b.kind === 'text') c += Math.min(b.text.length, textCap);
    else if (b.kind === 'media') c += MEDIA_TOKENS * 4;
    else c += b.text.length;
  }
  return c;
}

/** Characters per token for a custom counter, measured on a spread of the conversation's own text. */
function calibrate(msgs: readonly Msg[], head: number, count: (text: string) => number): number {
  const step = Math.max(1, Math.floor((msgs.length - head) / 48));
  const parts: string[] = [];
  for (let i = head; i < msgs.length; i += step) {
    for (const b of msgs[i]!.blocks) {
      if (b.text.length > 0) {
        parts.push(b.text.slice(0, 400));
        break;
      }
    }
  }
  const sample = parts.join('\n');
  if (sample.length === 0) return 4;
  const cpt = sample.length / Math.max(1, count(sample));
  return Math.min(10, Math.max(1, cpt));
}

/**
 * Compact a conversation by rule. No model is called, and the same input
 * always gives the same output.
 *
 * The result is the system messages, then one user message holding a digest of
 * everything older, then the most recent messages word for word. Everything
 * that was cut stays in `result.archive`, where `recall` can read it back.
 *
 * Pass the whole history each time, or pass the compacted messages plus the
 * archive from the previous call. Either way the digest is rebuilt from the
 * original messages, never from an older digest.
 */
export function compact(messages: readonly unknown[], options: CompactOptions = {}): CompactResult {
  const budget = Math.max(64, Math.floor(options.budget ?? 8000));
  const tailShare = Math.min(0.9, Math.max(0, options.tailShare ?? 0.25));
  const count = options.countTokens ?? estimateTokens;
  const baseHuman = options.humanText ?? defaultHumanText;
  const human = (t: string): string => (t.startsWith(MARK) ? '' : baseHuman(stripBrief(t)));
  const weights: SectionWeights = { ...DEFAULT_WEIGHTS, ...options.weights };
  const recallTool = options.recallToolName === undefined ? 'recall' : options.recallToolName;
  const st = options.stateTools ?? DEFAULT_STATE_TOOLS;
  const stateTools = st.global || st.sticky ? new RegExp(st.source, st.flags.replace(/[gy]/g, '')) : st;

  // 1. The full history: the archive plus whatever arrived since the last digest.
  const found = findDigest(messages);
  let history: unknown[];
  let carried = '';
  if (found !== undefined && options.archive !== undefined && options.archive.messages.length === found.covered) {
    history = options.archive.messages.concat(messages.slice(found.index + 1 + found.tail));
  } else {
    history = messages.slice();
    if (found !== undefined) carried = digestBody(found.text);
  }
  const format: Format =
    options.format !== undefined && options.format !== 'auto'
      ? options.format
      : (options.archive?.format ?? detectFormat(history));
  const msgs = normalize(history, format);
  const archive: Archive = { v: 1, format, messages: history };
  const n = msgs.length;

  // 2. Sizes.
  let head = 0;
  while (head < n && msgs[head]!.role === 'system') head++;
  let inputChars = 0;
  let media = 0;
  for (let i = head; i < n; i++) {
    for (const b of msgs[i]!.blocks) {
      inputChars += b.text.length;
      if (b.kind === 'media') media++;
    }
  }
  const cpt = options.countTokens !== undefined ? calibrate(msgs, head, count) : 4;
  const inputTokens = Math.ceil(inputChars / 4) + media * MEDIA_TOKENS;
  // The caller's own cut, when it has one. Nothing before it means nothing to fold.
  const hostCut = options.keepFrom === undefined ? undefined : Math.min(n, Math.max(head, Math.floor(options.keepFrom)));
  const fits = hostCut !== undefined ? hostCut === head : Math.ceil(inputChars / cpt) + media * MEDIA_TOKENS <= budget;
  if (fits && (options.force !== true || hostCut !== undefined)) {
    return {
      messages: history.slice(),
      digest: '',
      archive,
      stats: {
        compacted: false,
        messages: n,
        tailMessages: n - head,
        turns: 0,
        inputChars,
        inputTokens,
        outputTokens: Math.ceil(inputChars / cpt) + media * MEDIA_TOKENS,
        digestTokens: 0,
      },
    };
  }

  // 3. The recent messages kept word for word. A cut is only allowed where the
  //    kept part starts cleanly: never on a tool result whose call was cut.
  const budgetChars = Math.floor(budget * cpt);
  const tailRoom = Math.floor(budgetChars * tailShare);
  // One kept tool result never outgrows the room the kept messages have, so a small budget still has a digest.
  let blockCap = Math.max(200, Math.floor(options.tailBlockChars ?? 2000));
  if (options.tailBlockChars === undefined && TUNE.tailBlockShare > 0) {
    blockCap = Math.max(200, Math.min(blockCap, Math.floor(tailRoom * TUNE.tailBlockShare)));
  }
  const textCap = Math.max(blockCap, budgetChars >> 1);
  // Where each call sits, and for every start, the earliest call that a result
  // from there on answers. Keeping a result whose call was cut breaks the chat.
  const callAt = new Map<string, number>();
  for (let i = head; i < n; i++) {
    for (const b of msgs[i]!.blocks) if (b.kind === 'call' && b.id !== undefined && !callAt.has(b.id)) callAt.set(b.id, i);
  }
  const earliest = new Array<number>(n + 1).fill(Number.POSITIVE_INFINITY);
  for (let i = n - 1; i >= head; i--) {
    let e = earliest[i + 1]!;
    for (const b of msgs[i]!.blocks) {
      if (b.kind !== 'result' || b.id === undefined) continue;
      const at = callAt.get(b.id);
      if (at !== undefined && at < e) e = at;
    }
    earliest[i] = e;
  }
  const validStart = (i: number): boolean => {
    const m = msgs[i]!;
    if (earliest[i]! < i) return false;
    // The Responses API refuses an item whose reasoning item was left out.
    if (format === 'responses' && i > head) {
      const prev = history[i - 1];
      if (isObj(prev) && prev.type === 'reasoning') return false;
    }
    if (m.role === 'assistant') return true;
    if (m.role !== 'user') return false;
    for (const b of m.blocks) if (b.kind === 'result') return false;
    return true;
  };
  let cut = hostCut ?? n;
  let acc = 0;
  for (let i = n - 1; i >= head && hostCut === undefined; i--) {
    acc += tailCost(msgs[i]!, blockCap, textCap);
    if (acc > tailRoom) break;
    if (validStart(i)) cut = i;
  }
  if (n > head && hostCut === undefined) {
    // A request still waiting for its reply, a tool result still waiting to be
    // read, and a tool call still waiting for its result are always kept.
    const last = msgs[n - 1]!;
    const waiting = last.role !== 'assistant' || last.blocks.some((b) => b.kind === 'call');
    if (waiting) {
      let s = n - 1;
      while (s > head && !validStart(s)) s--;
      if (validStart(s) && s < cut) cut = s;
    }
  }

  // 4. The digest of everything before the cut.
  const turns = buildTurns(msgs, head, cut, human);
  const ledger = buildLedger(turns, stateTools);
  const tailRaw: unknown[] = [];
  // the caller's own kept messages are its to keep: they come back untouched
  for (let i = cut; i < n; i++) {
    tailRaw.push(hostCut !== undefined ? history[i] : shrinkMessage(history[i], msgs[i]!, blockCap, textCap, format, recallTool !== false));
  }
  const tailParts: string[] = [];
  let tailMedia = 0;
  for (const m of normalize(tailRaw, format)) {
    for (const b of m.blocks) {
      if (b.kind === 'media') tailMedia++;
      else if (b.text.length > 0) tailParts.push(b.text);
    }
  }
  const tailTokens = (tailParts.length > 0 ? count(tailParts.join('\n')) : 0) + tailMedia * MEDIA_TOKENS;

  const prepared = prepare(turns, ledger, options.lineWeights, recallTool !== false);
  // Where the latest request stands, read from all of it: the part the digest covers and the kept messages,
  // whose long tool calls and results are clipped.
  const work = weights.work > 0 ? buildWork(cut < n ? buildTurns(msgs, head, n, human) : turns) : undefined;
  const floorChars = Math.floor(budgetChars * 0.25);
  // with the caller's own cut the whole budget is the digest's
  let chars = hostCut !== undefined ? budgetChars : Math.max(floorChars, budgetChars - Math.ceil(tailTokens * cpt));
  let digest = '';
  let digestTokens = 0;
  for (let round = 0; round < 4; round++) {
    digest = renderDigest({ turns, ledger, prepared, chars, weights, covered: n, tail: n - cut, recallTool, recallHint: options.recallHint, carried, work });
    digestTokens = count(digest);
    const target = hostCut !== undefined ? budget : Math.max(budget - tailTokens, Math.floor(budget * 0.25));
    if (digestTokens <= target) break;
    chars = Math.floor(chars * (target / digestTokens) * 0.97);
  }

  // 5. Assemble.
  const out: unknown[] = history.slice(0, head);
  out.push({ role: 'user', content: digest });
  for (const m of tailRaw) out.push(m);
  return {
    messages: out,
    digest,
    archive,
    stats: {
      compacted: true,
      messages: n,
      tailMessages: n - cut,
      turns: turns.length,
      inputChars,
      inputTokens,
      outputTokens: digestTokens + tailTokens,
      digestTokens,
    },
  };
}
