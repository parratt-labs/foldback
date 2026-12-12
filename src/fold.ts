/**
 * Compaction for a loop that calls the model again and again: an agent, a chat
 * server, a framework adapter.
 *
 * `compact` folds a conversation whenever it is over budget, so every call
 * would cut in a new place and the provider's prompt cache would never match.
 * `fold` folds only once the messages pass `trigger`, and always at the same
 * points. The points are worked out from the history alone, so the same
 * history gives the same messages in any process. Between two points the
 * messages sent only grow at the end, which is what a prompt cache needs.
 *
 * Once anything has been folded away it also puts the brief, the archived
 * lines that match what the person just asked, in front of their newest
 * message. The brief stays the same for the whole turn.
 */
import { compact } from './compact.js';
import { rebrief, stripBrief } from './brief.js';
import { defaultHumanText, detectFormat, isObj, normalize } from './normalize.js';
import { MARK } from './render.js';
import { estimateFoldTokens, estimateTokens } from './tokens.js';
import type { Archive, CompactOptions, Format, Role } from './types.js';

export interface FoldOptions
  extends Pick<
    CompactOptions,
    'tailShare' | 'humanText' | 'stateTools' | 'tailBlockChars' | 'recallToolName' | 'weights' | 'lineWeights'
  > {
  /** Your model's tokenizer. Default: characters / 3, on the safe side for code and JSON. */
  countTokens?: (text: string) => number;
  /** The model's context window, in tokens. Default 128,000. */
  window?: number;
  /** Fold once the messages pass this many tokens. Default 70% of `window`. */
  trigger?: number;
  /** What a fold brings the messages down to, in tokens. Default 40% of `window`. */
  budget?: number;
  /** Most tokens for the brief in front of the newest message. 0 leaves it out. Default 600. */
  briefTokens?: number;
  /** Put the brief inside the newest message (default), or in a message of its own just before it. */
  briefPlacement?: 'inside' | 'before';
  /** Shape of the messages. Default: detected. */
  format?: Format | 'auto';
}

export interface FoldResult {
  /** The messages to send the model. */
  messages: unknown[];
  /** For each message sent, the index of the history message it stands for: -1 for the digest and a brief of its own. */
  sources: number[];
  /** True when older messages were folded into a digest. */
  compacted: boolean;
  /** The whole history, for `recall`. */
  archive: Archive;
  /** Estimated tokens of `messages`. */
  tokens: number;
}

/** What one message costs and whether the person wrote it. */
interface Meta {
  role: Role;
  tokens: number;
  /** Text of a user message with no tool results in it, else ''. */
  said: string;
}

/** One fold, kept for as long as its messages are alive. */
interface Entry {
  prefix: unknown[];
  key: string;
  count: (text: string) => number;
  human: ((text: string) => string) | undefined;
  messages: unknown[];
  sources: number[];
  tokens: number;
  cut: number;
  archive: Archive;
  /** Per message from the person: its brief, and the message with the brief, made once. */
  briefs: Map<number, { said: unknown; text: string; tokens: number; inside?: unknown; before?: unknown }>;
}

const OVERHEAD = 4;
const MEDIA_TOKENS = 1000;
const metas = new WeakMap<(text: string) => number, Map<Format, WeakMap<object, Meta>>>();
const entries = new WeakMap<object, Entry[]>();

function metaCache(count: (text: string) => number, format: Format): WeakMap<object, Meta> {
  let byFormat = metas.get(count);
  if (byFormat === undefined) metas.set(count, (byFormat = new Map()));
  let cache = byFormat.get(format);
  if (cache === undefined) byFormat.set(format, (cache = new WeakMap()));
  return cache;
}

function metaOf(m: unknown, format: Format, count: (text: string) => number, cache: WeakMap<object, Meta>): Meta {
  if (isObj(m)) {
    const hit = cache.get(m);
    if (hit !== undefined) return hit;
  }
  const nm = normalize([m], format)[0]!;
  let chars = 0;
  let media = 0;
  let result = false;
  const texts: string[] = [];
  const all: string[] = [];
  for (const b of nm.blocks) {
    chars += b.text.length;
    if (b.kind === 'media') media++;
    else if (b.kind === 'result') result = true;
    else if (b.kind === 'text') texts.push(b.text);
    if (count !== estimateTokens && count !== estimateFoldTokens && b.text.length > 0) all.push(b.text);
  }
  const body =
    count === estimateFoldTokens ? Math.ceil(chars / 3) : count === estimateTokens ? Math.ceil(chars / 4) : count(all.join('\n'));
  const meta: Meta = {
    role: nm.role,
    tokens: body + media * MEDIA_TOKENS + OVERHEAD,
    said: nm.role === 'user' && !result ? texts.join('\n') : '',
  };
  if (isObj(m)) cache.set(m, meta);
  return meta;
}

function samePrefix(prefix: readonly unknown[], history: readonly unknown[]): boolean {
  for (let i = prefix.length - 1; i >= 0; i--) if (prefix[i] !== history[i]) return false;
  return true;
}

/** The brief, inside the message or as a message of its own. */
function withBrief(m: unknown, brief: string, format: Format): unknown {
  if (!isObj(m)) return m;
  const c = m.content;
  if (typeof c === 'string') return { ...m, content: `${brief}\n\n${c}` };
  if (Array.isArray(c)) {
    const part = format === 'responses' ? { type: 'input_text', text: brief } : { type: 'text', text: brief };
    return { ...m, content: [part, ...c] };
  }
  return m;
}

/**
 * The messages to send the model for this history. Pass the whole history
 * every time, never the messages a previous call returned.
 */
export function fold(history: readonly unknown[], options: FoldOptions = {}): FoldResult {
  if (!Array.isArray(history)) throw new TypeError('foldback: fold() takes an array of messages');
  const format: Format = options.format !== undefined && options.format !== 'auto' ? options.format : detectFormat(history);
  const count = options.countTokens ?? estimateFoldTokens;
  const window = Math.max(1000, Math.floor(options.window ?? 128_000));
  const budget = Math.max(64, Math.floor(options.budget ?? window * 0.4));
  const trigger = Math.max(Math.floor(budget * 1.25), Math.floor(options.trigger ?? window * 0.7));
  // Past this the estimate is not trusted: the real size of the last fold is checked.
  const hard = Math.max(Math.floor(window * 0.85), Math.floor(trigger * 1.1));
  const briefTokens = Math.max(0, Math.floor(options.briefTokens ?? 600));
  const human = options.humanText ?? defaultHumanText;
  const cache = metaCache(count, format);
  const n = history.length;
  const meta = history.map((m) => metaOf(m, format, count, cache));
  const isHuman = (i: number): boolean => {
    const said = meta[i]!.said;
    return said.length > 0 && !said.startsWith(MARK) && human(stripBrief(said)).trim().length > 0;
  };
  let head = 0;
  while (head < n && meta[head]!.role === 'system') head++;
  let headTokens = 0;
  for (let i = 0; i < head; i++) headTokens += meta[i]!.tokens;

  // 1. Where the folds fall, from the history alone: each time the messages
  //    would pass `trigger`, everything so far is folded down to `budget`.
  let p = 0;
  let size = 0;
  for (let k = 0; k < n; k++) {
    size += meta[k]!.tokens;
    if (size > trigger && k >= head) {
      p = k + 1;
      size = headTokens + budget;
    }
  }
  if (p === 0) {
    const all = history.slice();
    return {
      messages: all,
      sources: all.map((_, i) => i),
      compacted: false,
      archive: { v: 1, format, messages: all },
      tokens: size,
    };
  }

  const key = JSON.stringify([
    format,
    budget,
    options.tailShare,
    options.tailBlockChars,
    options.recallToolName,
    options.weights,
    options.lineWeights,
    options.stateTools === undefined ? null : String(options.stateTools),
  ]);
  const foldAt = (at: number): Entry => {
    const last = history[at - 1];
    const list = isObj(last) ? entries.get(last) : undefined;
    if (list !== undefined) {
      for (const e of list) {
        if (e.prefix.length === at && e.key === key && e.count === count && e.human === options.humanText && samePrefix(e.prefix, history)) {
          return e;
        }
      }
    }
    const prefix = history.slice(0, at);
    const r = compact(prefix, {
      budget,
      format,
      force: true,
      tailShare: options.tailShare,
      countTokens: count,
      humanText: options.humanText,
      stateTools: options.stateTools,
      tailBlockChars: options.tailBlockChars,
      recallToolName: options.recallToolName,
      weights: options.weights,
      lineWeights: options.lineWeights,
    });
    const tail = r.stats.tailMessages;
    const lead = r.messages.length - 1 - tail;
    const sources: number[] = [];
    for (let i = 0; i < lead; i++) sources.push(i);
    sources.push(-1);
    for (let i = at - tail; i < at; i++) sources.push(i);
    let tokens = 0;
    for (const m of r.messages) tokens += metaOf(m, format, count, cache).tokens;
    const e: Entry = {
      prefix,
      key,
      count,
      human: options.humanText,
      messages: r.messages,
      sources,
      tokens,
      cut: at - tail,
      archive: r.archive,
      briefs: new Map(),
    };
    if (isObj(last)) {
      const kept = (list ?? []).filter((x) => x.key !== key || x.count !== count || x.human !== options.humanText).slice(-3);
      kept.push(e);
      entries.set(last, kept);
    }
    return e;
  };

  // 2. What is sent for a fold at `at`: the fold, what came after it, and the
  //    briefs. The newest message from the person when the fold was made, and
  //    each one since, carries a brief, and keeps it: what was sent before
  //    stays the same, so the cached prefix still matches.
  const build = (at: number) => {
    const entry = foldAt(at);
    const base = entry.messages.concat(history.slice(at));
    const messages = base.slice();
    const sources = entry.sources.slice();
    for (let i = at; i < n; i++) sources.push(i);
    const targets: number[] = [];
    if (briefTokens > 0) {
      for (let i = at - 1; i >= Math.max(entry.cut, head); i--) {
        if (isHuman(i)) {
          targets.push(i);
          break;
        }
      }
      for (let i = at; i < n; i++) if (isHuman(i)) targets.push(i);
    }
    const briefCost = new Map<number, number>();
    // from the end, so the places of the earlier ones do not move
    for (let t = targets.length - 1; t >= 0; t--) {
      const h = targets[t]!;
      const pos = h >= at ? entry.messages.length + (h - at) : entry.sources.indexOf(h);
      if (pos < 0) continue;
      let b = entry.briefs.get(h);
      if (b === undefined || b.said !== history[h]) {
        const text = rebrief(entry.archive, human(stripBrief(meta[h]!.said)), {
          maxTokens: briefTokens,
          countTokens: count,
          visible: base.slice(0, pos + 1),
          recallToolName: options.recallToolName,
        });
        b = { said: history[h], text, tokens: text.length > 0 ? count(text) + OVERHEAD : 0 };
        entry.briefs.set(h, b);
      }
      if (b.tokens === 0) continue;
      briefCost.set(h, b.tokens);
      if (options.briefPlacement === 'before') {
        b.before ??= { role: 'user', content: b.text };
        messages.splice(pos, 0, b.before);
        sources.splice(pos, 0, -1);
      } else {
        b.inside ??= withBrief(messages[pos], b.text, format);
        messages[pos] = b.inside;
      }
    }
    // the first message after the fold that takes the real size past `hard`
    let tokens = entry.tokens;
    for (const [h, c] of briefCost) if (h < at) tokens += c;
    let over = -1;
    for (let k = at; k < n; k++) {
      tokens += meta[k]!.tokens + (briefCost.get(k) ?? 0);
      if (over === -1 && tokens > hard) over = k + 1;
    }
    return { messages, sources, tokens, over };
  };

  // 3. The estimate can miss, since briefs and the fold itself are only
  //    measured once made: where the real size passes `hard`, fold again.
  let view = build(p);
  for (let guard = 0; guard < 3 && view.over > p; guard++) {
    p = view.over;
    view = build(p);
  }

  return {
    messages: view.messages,
    sources: view.sources,
    compacted: true,
    archive: { v: 1, format, messages: history.slice() },
    tokens: view.tokens,
  };
}
