/**
 * LongMemEval: does foldback keep what matters in long everyday chats as well
 * as a summary written by the model? The rest of bench/ is about coding
 * sessions; this is a person talking to an assistant.
 *
 * Same method as live.ts, which gave the published numbers. The model under
 * test writes a summary of the whole chat, timed. foldback compacts the same
 * chat to the same size, never more text. The model answers the benchmark's
 * question from each version, each in its own request. One judge, which does
 * not see which version an answer came from, marks every version's answer to
 * a question in a single request, by LongMemEval's own marking rules.
 *
 * Versions: the LLM summary; foldback (the digest alone); foldback + brief
 * (the digest in 60% of the room and a brief for the question in up to 40%);
 * the end of the chat in the same room; nothing at all.
 *
 * Data: LongMemEval-S, cleaned (Wu et al., ICLR 2025, MIT licence), from
 * https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned. 500
 * questions, each with its own chat of about 48 conversations and 115,000
 * tokens. Put longmemeval_s_cleaned.json in bench/data/longmemeval/.
 *
 * One question in five, by a hash of its id, is development data: look at it
 * and tune on it. The rest is the verdict set: never tune on it.
 *
 *   npm run bench:longmemeval -- [--split dev|verdict] [--per-type 20] [--room 4000]
 *       Free (the default): is the reference answer still in foldback's version? No model is called.
 *   DEEPSEEK_API_KEY=... npm run bench:longmemeval -- --run --max-usd 4 [--split verdict] [--per-type 20] [--out FILE]
 *       Paid: the full test. Refuses to start without a cap, or if the cap would leave less than --reserve (default $5) on the account.
 *
 * --run sends the benchmark's chats to DeepSeek; they are public. Every reply
 * is cached on disk, so a rerun costs nothing and a stopped run picks up
 * where it left off.
 */
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { performance } from 'node:perf_hooks';
import { compact, estimateTokens, rebrief } from '../src/index.js';
import { isObj, lastChars, loose, render } from './cases.js';
import type { Obj } from './cases.js';

const args = process.argv.slice(2);
const arg = (name: string): string | undefined => {
  const i = args.indexOf(`--${name}`);
  return i !== -1 ? args[i + 1] : undefined;
};
const num = (name: string, fallback: number): number => (arg(name) !== undefined ? Number(arg(name)) : fallback);

const DATA = arg('data') ?? join('bench', 'data', 'longmemeval', 'longmemeval_s_cleaned.json');
const SPLIT = arg('split') ?? 'verdict';
const PER_TYPE = num('per-type', 20);
/** --check only: the room given to foldback, in tokens. The paid run takes the room from the LLM's summary. */
const ROOM = num('room', 4000);
const OUT = arg('out') ?? join('bench', 'results', `longmemeval-${SPLIT}.json`);
const CACHE = arg('cache') ?? join('bench', 'data', 'live-cache');
/** Stop sending new requests before this much would be spent in this run. Required for --run. */
const MAX_USD = num('max-usd', 0);
/** Refuse to start unless this much would still be left on the DeepSeek account at the cap. */
const RESERVE = num('reserve', 5);
/** Questions worked on at once. */
const AT_ONCE = num('at-once', 10);
/** Most tokens the model may write for its summary, thinking included. A reply cut off before the summary gets twice this, once. */
const SUMMARY_TOKENS = num('summary-tokens', 16_000);
/** The share of the room given to the brief written for the question; the digest gets the rest. Same as live.ts. */
const BRIEF_SHARE = num('brief-share', 0.4);

const TYPES = [
  'single-session-user',
  'single-session-assistant',
  'single-session-preference',
  'multi-session',
  'knowledge-update',
  'temporal-reasoning',
];

// ---------------------------------------------------------------- the data

interface Turn {
  role: string;
  content: string;
  has_answer?: boolean;
}

interface Item {
  question_id: string;
  question_type: string;
  question: string;
  question_date: string;
  answer: unknown;
  answer_session_ids: string[];
  haystack_dates: string[];
  haystack_session_ids: string[];
  haystack_sessions: Turn[][];
}

interface Msg {
  role: 'user' | 'assistant';
  content: string;
}

const hashOf = (id: string): string => createHash('sha256').update(id).digest('hex');
const isDev = (id: string): boolean => parseInt(hashOf(id).slice(0, 8), 16) % 5 === 0;
const abstains = (q: Item): boolean => q.question_id.endsWith('_abs');

/** The questions of a split, at most `perType` of each type, taken in turn so that any first part of a run covers every type alike. */
function pick(data: Item[], split: string, perType: number): Item[] {
  const pool = data.filter((q) => (split === 'dev' ? isDev(q.question_id) : !isDev(q.question_id)));
  const byType = TYPES.map((t) =>
    pool
      .filter((q) => q.question_type === t)
      .sort((a, b) => hashOf(a.question_id).localeCompare(hashOf(b.question_id)))
      .slice(0, perType),
  );
  const out: Item[] = [];
  for (let i = 0; i < perType; i++) for (const list of byType) if (list[i] !== undefined) out.push(list[i]!);
  return out;
}

const when = (d: string): number => Date.parse(d.replace(/\s*\(.*?\)\s*/, ' '));

/**
 * The question's chat as one conversation: its sessions in date order, each
 * opening with the date it took place, as a chat app would show it.
 * `evidence` holds the indexes of the messages the benchmark marks as holding the answer.
 */
function toChat(q: Item): { messages: Msg[]; evidence: number[] } {
  const order = q.haystack_sessions.map((_, i) => i).sort((a, b) => when(q.haystack_dates[a]!) - when(q.haystack_dates[b]!) || a - b);
  const messages: Msg[] = [];
  const evidence: number[] = [];
  for (const i of order) {
    q.haystack_sessions[i]!.forEach((t, k) => {
      if (t.has_answer === true) evidence.push(messages.length);
      messages.push({ role: t.role === 'assistant' ? 'assistant' : 'user', content: k === 0 ? `[${q.haystack_dates[i]}] ${t.content}` : t.content });
    });
  }
  return { messages, evidence };
}

function load(): Item[] {
  if (!existsSync(DATA)) {
    console.error(`No data at ${DATA}. Download longmemeval_s_cleaned.json from https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned`);
    process.exit(1);
  }
  const data = JSON.parse(readFileSync(DATA, 'utf8')) as Item[];
  return pick(data, SPLIT, PER_TYPE);
}

// ---------------------------------------------------------------- the free check

/** The reference answer is quoted in the chat, so its presence in a version can be checked without a model. */
function quotedAnswer(q: Item, messages: Msg[], evidence: number[]): string | undefined {
  if (abstains(q) || q.question_type === 'single-session-preference') return undefined;
  const ref = loose(String(q.answer)).replace(/[.!]+$/, '');
  if (ref.length < 2) return undefined;
  const ev = loose(evidence.map((i) => messages[i]!.content).join('\n'));
  return ev.includes(ref) ? ref : undefined;
}

/** Sentences of the evidence messages, to see whether any of them made it into a version. */
const evidenceLines = (messages: Msg[], evidence: number[]): string[] =>
  evidence
    .flatMap((i) => messages[i]!.content.split(/\n+|(?<=[.!?])\s+/))
    .map(loose)
    .filter((l) => l.length >= 30);

function check(items: Item[]): void {
  const rows = items.map((q) => {
    const { messages, evidence } = toChat(q);
    const ref = quotedAnswer(q, messages, evidence);
    const lines = evidenceLines(messages, evidence);
    const t0 = performance.now();
    const full = compact(messages, { budget: ROOM });
    const ms = performance.now() - t0;
    const fullText = loose(render(full.messages));
    const small = compact(messages, { budget: Math.floor(ROOM * (1 - BRIEF_SHARE)) });
    const smallText = render(small.messages);
    const brief = rebrief(small.archive, q.question, { maxTokens: Math.floor(ROOM * BRIEF_SHARE), visible: smallText });
    const withBrief = loose(`${smallText}\n${brief}`);
    const tailFrom = messages.length - full.stats.tailMessages;
    return {
      type: q.question_type,
      quoted: ref !== undefined,
      digest: ref !== undefined && fullText.includes(ref),
      brief: ref !== undefined && withBrief.includes(ref),
      lineDigest: lines.some((l) => fullText.includes(l)),
      lineBrief: lines.some((l) => withBrief.includes(l)),
      hasLines: lines.length > 0,
      inTail: evidence.some((i) => i >= tailFrom),
      chars: messages.reduce((n, m) => n + m.content.length, 0),
      ms,
    };
  });
  const pct = (a: number, b: number): string => (b === 0 ? '  n/a' : `${Math.round((100 * a) / b)}%`.padStart(5));
  console.log(`\nFree check, ${SPLIT} split: ${items.length} questions, foldback's room ${ROOM} tokens (the brief takes up to ${Math.round(BRIEF_SHARE * 100)}% of it).`);
  console.log('Answer quoted in the chat: is it still there? And is any sentence of a message holding the answer still there?');
  console.log(`${'type'.padEnd(26)} ${'n'.padStart(3)}  quoted  digest  +brief   sentence: digest  +brief`);
  for (const t of [...TYPES, 'all']) {
    const rs = rows.filter((r) => t === 'all' || r.type === t);
    const qd = rs.filter((r) => r.quoted);
    const ld = rs.filter((r) => r.hasLines);
    console.log(
      `${t.padEnd(26)} ${String(rs.length).padStart(3)}  ${String(qd.length).padStart(6)}  ${pct(qd.filter((r) => r.digest).length, qd.length)}   ${pct(qd.filter((r) => r.brief).length, qd.length)}` +
        `             ${pct(ld.filter((r) => r.lineDigest).length, ld.length)}   ${pct(ld.filter((r) => r.lineBrief).length, ld.length)}`,
    );
  }
  const chars = rows.reduce((n, r) => n + r.chars, 0);
  const ms = rows.map((r) => r.ms).sort((a, b) => a - b);
  console.log(
    `evidence inside the kept tail: ${rows.filter((r) => r.inTail).length}; chats: ${chars} characters in all (about ${Math.round(chars / 4 / 1000)}k tokens at 4 a token); ` +
      `foldback took ${ms[Math.floor(ms.length / 2)]!.toFixed(0)} ms a chat (median), ${ms[ms.length - 1]!.toFixed(0)} ms at most`,
  );
}

// ---------------------------------------------------------------- the model

interface Provider {
  name: string;
  base: string;
  key: string;
  model: string;
  slots: number;
}

const key = process.env.DEEPSEEK_API_KEY ?? '';
const DS: Provider = { name: 'deepseek', base: 'https://api.deepseek.com', key, model: process.env.DEEPSEEK_MODEL ?? 'deepseek-flash', slots: 16 };
/** Dollars per million tokens, as measured in December 2026 and rounded up (see live.ts). */
const PRICE = { input: 0.15, cached: 0.03, output: 0.45 };

const spend = { calls: 0, cached: 0, input: 0, inputCached: 0, output: 0, usd: 0 };
let paid = 0;
let held = 0;
let capped = false;
let running = 0;
const waiting: (() => void)[] = [];

async function slot<T>(run: () => Promise<T>): Promise<T> {
  while (running >= DS.slots) await new Promise<void>((ok) => waiting.push(ok));
  running++;
  try {
    return await run();
  } finally {
    running--;
    waiting.shift()?.();
  }
}

interface Reply {
  message: Obj;
  usage: Obj;
  ms: number;
  finish?: string;
}

const sleep = (ms: number): Promise<void> => new Promise((ok) => setTimeout(ok, ms));

/**
 * One chat completion, cached on disk by request. While it is in flight, the
 * most it can cost (every input token uncached, every output token used) is
 * held against the cap, so the cap is never passed.
 */
async function chat(messages: Obj[], opts: { maxTokens: number; json?: boolean }): Promise<Reply> {
  const body: Obj = { model: DS.model, messages, max_tokens: opts.maxTokens, temperature: 0 };
  if (opts.json === true) body.response_format = { type: 'json_object' };
  const id = createHash('sha256').update(DS.base + JSON.stringify({ model: DS.model, messages, opts })).digest('hex');
  const file = join(CACHE, `${id}.json`);
  if (existsSync(file)) {
    spend.cached++;
    return JSON.parse(readFileSync(file, 'utf8')) as Reply;
  }
  const size = JSON.stringify(messages).length;
  const hold = ((size / 3) * PRICE.input + opts.maxTokens * PRICE.output) / 1e6;
  return slot(async () => {
    if (paid + held + hold > MAX_USD) {
      capped = true;
      throw new Error(`spend cap of $${MAX_USD} reached`);
    }
    held += hold;
    try {
      let lastError = '';
      for (let attempt = 0; attempt < 4; attempt++) {
        const t0 = performance.now();
        try {
          const res = await fetch(`${DS.base}/chat/completions`, {
            method: 'POST',
            headers: { 'content-type': 'application/json', authorization: `Bearer ${DS.key}` },
            body: JSON.stringify(body),
            signal: AbortSignal.timeout(900_000),
          });
          const text = await res.text();
          if (!res.ok) {
            lastError = `${res.status} ${text.slice(0, 300)}`;
            if (res.status === 400 || res.status === 401 || res.status === 402 || res.status === 403 || res.status === 422) break;
            await sleep(2000 * 2 ** attempt);
            continue;
          }
          const data = JSON.parse(text) as Obj;
          const choice = Array.isArray(data.choices) ? (data.choices[0] as Obj) : undefined;
          const message = choice !== undefined && isObj(choice.message) ? choice.message : undefined;
          if (message === undefined) {
            lastError = `no message in reply: ${text.slice(0, 200)}`;
            continue;
          }
          const usage = isObj(data.usage) ? data.usage : {};
          const hit = Number(usage.prompt_cache_hit_tokens ?? 0);
          const input = Number(usage.prompt_tokens ?? 0);
          const output = Number(usage.completion_tokens ?? 0);
          const cost = ((input - hit) * PRICE.input + hit * PRICE.cached + output * PRICE.output) / 1e6;
          spend.calls++;
          spend.input += input;
          spend.inputCached += hit;
          spend.output += output;
          spend.usd += cost;
          paid += cost;
          const reply: Reply = { message, usage, ms: performance.now() - t0, finish: String(choice?.finish_reason ?? '') };
          mkdirSync(CACHE, { recursive: true });
          writeFileSync(file, JSON.stringify(reply));
          return reply;
        } catch (e) {
          lastError = String(e);
          await sleep(2000 * 2 ** attempt);
        }
      }
      throw new Error(`${DS.model}: ${lastError}`);
    } finally {
      held -= hold;
    }
  });
}

function jsonOf(message: Obj): Obj | undefined {
  const text = typeof message.content === 'string' ? message.content : '';
  const a = text.indexOf('{');
  const b = text.lastIndexOf('}');
  if (a === -1 || b <= a) return undefined;
  try {
    const v: unknown = JSON.parse(text.slice(a, b + 1));
    return isObj(v) ? v : undefined;
  } catch {
    return undefined;
  }
}

const SYSTEM = 'You are a careful assistant. Follow the instructions at the end of the message exactly.';

async function askJson(user: string, maxTokens: number): Promise<Obj> {
  const messages: Obj[] = [
    { role: 'system', content: SYSTEM },
    { role: 'user', content: user },
  ];
  let r = await chat(messages, { maxTokens, json: true });
  let data = jsonOf(r.message);
  if (data === undefined) {
    // a thinking model that ran out of room before it answered
    r = await chat(messages, { maxTokens: maxTokens * 3, json: true });
    data = jsonOf(r.message);
  }
  if (data === undefined) {
    const head = typeof r.message.content === 'string' ? r.message.content.slice(0, 160).replace(/\s+/g, ' ') : '';
    throw new Error(`reply was not JSON (finish: ${r.finish ?? '?'}; ${head.length > 0 ? `starts "${head}"` : 'no text'})`);
  }
  return data;
}

// ---------------------------------------------------------------- the versions

/** live.ts asks for the same kind of summary of a coding session; this one is for a chat with a person. */
const SUMMARY_TASK =
  `The transcript above is a long conversation between a user and an AI assistant, made of many separate chats, each starting with its date. The assistant's context window is full. Write the summary that will replace it. ` +
  `The assistant will carry on the conversation with nothing but your summary, so keep everything it may need later, and be exact: names, dates, numbers, places, and the user's own words for what they said about themselves.\n\n` +
  `Use these sections:\n` +
  `1. About the user: everything they said about themselves, their life, work, people, pets, belongings, plans and preferences, with the date of the chat it came from\n` +
  `2. Each chat in order, with its date: what the user asked for, and the specifics of the assistant's answer (names, numbers, recommendations, lists)\n` +
  `3. Changes: anything the user later updated or corrected, with the earlier and the latest value\n` +
  `4. What was being discussed at the end, and anything still open\n\n` +
  `Write up to about 3,000 words. Return only the summary.`;

async function summarise(text: string): Promise<{ summary: string; ms: number }> {
  const messages: Obj[] = [
    { role: 'system', content: SYSTEM },
    { role: 'user', content: `<transcript>\n${text}\n</transcript>\n\n${SUMMARY_TASK}` },
  ];
  const textOf = (r: Reply): string => (typeof r.message.content === 'string' ? r.message.content.trim() : '');
  let r = await chat(messages, { maxTokens: SUMMARY_TOKENS });
  let ms = r.ms;
  if (textOf(r).length < 200 && r.finish === 'length') {
    // a thinking model can spend all its room thinking before it writes: give it twice the room, once,
    // and count both waits, as a user would
    r = await chat(messages, { maxTokens: SUMMARY_TOKENS * 2 });
    ms += r.ms;
  }
  const summary = textOf(r);
  if (summary.length < 200) throw new Error(`no summary came back (finish: ${r.finish ?? '?'})`);
  return {
    summary: `This conversation is being continued from an earlier one that ran out of context. Summary of it:\n\n${summary}`,
    ms,
  };
}

const READ_ONE_TASK =
  `You are the assistant in a long conversation with this user. The context above is what you have of the conversation so far; ` +
  `a block of lines quoted from earlier in the conversation may follow below. ` +
  `Answer the user's question from them, briefly: a name, a number, a date, a short list, or one or two sentences. ` +
  `If they do not hold what you need to answer, answer exactly "unknown". Do not guess.`;

async function readOne(q: Item, context: string, extra: string): Promise<string> {
  const data = await askJson(
    `<context>\n${context}\n</context>\n\n${READ_ONE_TASK}\n\n${extra.length > 0 ? extra + '\n\n' : ''}` +
      `Current date: ${q.question_date}\nQuestion: ${q.question}\n\nReturn only JSON: {"answer":"..."}`,
    3000,
  );
  const a = data.answer;
  return typeof a === 'string' ? a : a === undefined ? 'unknown' : JSON.stringify(a);
}

// ---------------------------------------------------------------- marking

/**
 * LongMemEval's own marking rules (src/evaluation/evaluate_qa.py in
 * github.com/xiaowu0162/LongMemEval, MIT licence), reworded to mark several
 * answers in one request.
 */
const PLAIN =
  'Mark an answer correct if it contains the correct answer, is equivalent to it, or contains all the intermediate steps to get it. If it only contains a subset of the information the correct answer needs, mark it incorrect.';
const RULE: Record<string, { label: string; rule: string }> = {
  'single-session-user': { label: 'Correct answer', rule: PLAIN },
  'single-session-assistant': { label: 'Correct answer', rule: PLAIN },
  'multi-session': { label: 'Correct answer', rule: PLAIN },
  'temporal-reasoning': {
    label: 'Correct answer',
    rule: `${PLAIN} Do not penalise off-by-one errors in a number of days, weeks or months: if the correct answer is 18 days and an answer says 19, it is still correct.`,
  },
  'knowledge-update': {
    label: 'Correct answer',
    rule: 'Mark an answer correct if it contains the correct answer. If it gives some earlier information along with the updated answer, it is still correct as long as the updated answer is the one required.',
  },
  'single-session-preference': {
    label: 'Rubric for the desired personalised answer',
    rule: "Mark an answer correct if it satisfies the rubric. It need not reflect every point of the rubric: it is correct as long as it recalls and uses the user's personal information correctly.",
  },
  abstain: {
    label: 'Why it cannot be answered',
    rule: 'This question cannot be answered from the conversation. Mark an answer correct if it identifies the question as unanswerable: it may say the information is unknown or incomplete, or that some other information was given but not what was asked.',
  },
};

/** Answers that need no judge. "unknown" is right only when the question cannot be answered; an answer holding the reference word for word is right. */
function plainGrade(q: Item, answer: string): boolean | undefined {
  const a = loose(answer).replace(/[.!]+$/, '');
  if (a.length === 0) return false;
  if (a === 'unknown') return abstains(q);
  if (abstains(q) || q.question_type === 'single-session-preference') return undefined;
  const r = loose(String(q.answer)).replace(/[.!]+$/, '');
  if (r.length >= 3 && a.includes(r)) return true;
  return undefined;
}

let unmarked = 0;

/** Every version's answer to a question, each distinct answer once and with no version names, in one request: the same answer always gets the same mark. */
async function mark(q: Item, answers: Record<string, string>): Promise<Record<string, boolean>> {
  const marks = new Map<string, boolean>();
  const open = new Map<string, string>();
  for (const answer of Object.values(answers)) {
    const k = loose(answer);
    if (marks.has(k) || open.has(k)) continue;
    const plain = plainGrade(q, answer);
    if (plain === undefined) open.set(k, answer);
    else marks.set(k, plain);
  }
  if (open.size > 0) {
    const keys = [...open.keys()].sort();
    const items = keys.map((k, n) => ({ n: n + 1, answer: open.get(k) }));
    const { label, rule } = RULE[abstains(q) ? 'abstain' : q.question_type]!;
    const data = await askJson(
      `Question: ${q.question}\n${label}: ${String(q.answer)}\n\nAnswers to mark:\n${JSON.stringify(items, null, 1)}\n\n${rule}\n\n` +
        `Return only JSON: {"grades":[{"n":1,"correct":true or false}, ...]} with one entry for each of the ${items.length} answers.`,
      2000,
    );
    for (const g of Array.isArray(data.grades) ? data.grades : []) {
      if (!isObj(g)) continue;
      const k = keys[Number(g.n) - 1];
      if (k !== undefined) marks.set(k, g.correct === true || g.correct === 'true');
    }
    for (const k of keys) {
      if (marks.has(k)) continue;
      unmarked++;
      marks.set(k, false);
    }
  }
  return Object.fromEntries(Object.entries(answers).map(([arm, a]) => [arm, marks.get(loose(a)) === true]));
}

// ---------------------------------------------------------------- one question

const ARMS = ['llm', 'brief', 'foldback', 'tail', 'none'] as const;
type Arm = (typeof ARMS)[number];
const LABEL: Record<Arm, string> = {
  llm: 'LLM summary',
  brief: 'foldback + brief',
  foldback: 'foldback, digest alone',
  tail: 'end of the chat, same size',
  none: 'nothing kept',
};

interface Row {
  id: string;
  type: string;
  abstain: boolean;
  question: string;
  reference: string;
  /** Characters each version gave the model (the brief counted in for foldback + brief). */
  chars: Record<Arm, number>;
  answers: Record<Arm, string>;
  correct: Record<Arm, boolean>;
  /** The reference answer is quoted in the chat: is it still in each version? */
  quoted?: Partial<Record<Arm, boolean>>;
  llmMs: number;
  foldbackMs: number;
  evidenceInTail: boolean;
  texts: { llm: string; foldback: string; digest: string; brief: string };
}

async function runOne(q: Item): Promise<Row> {
  const { messages: history, evidence } = toChat(q);
  const text = render(history);
  const s = await summarise(text);
  const llm = s.summary;

  // foldback at the same size: never more text than the LLM's version
  let foldbackMs = 0;
  const foldAt = (share: number): { folded: ReturnType<typeof compact>; text: string } => {
    let budget = Math.floor(estimateTokens(llm) * share);
    for (let round = 0; ; round++) {
      const t0 = performance.now();
      const folded = compact(history, { budget });
      foldbackMs = performance.now() - t0;
      const out = render(folded.messages);
      if (out.length <= llm.length * share) return { folded, text: out };
      if (round === 60) throw new Error('foldback did not fit the room');
      budget = Math.floor(budget * 0.96);
    }
  };
  const small = foldAt(1 - BRIEF_SHARE);
  const brief = rebrief(small.folded.archive, q.question, { maxTokens: Math.floor(estimateTokens(llm) * BRIEF_SHARE), visible: small.text });
  const full = foldAt(1);

  const versions: Record<Arm, { context: string; extra: string }> = {
    llm: { context: llm, extra: '' },
    brief: { context: small.text, extra: brief },
    foldback: { context: full.text, extra: '' },
    tail: { context: lastChars(text, llm.length), extra: '' },
    none: { context: '(nothing)', extra: '' },
  };
  const answers = Object.fromEntries(
    await Promise.all(ARMS.map(async (a) => [a, await readOne(q, versions[a].context, versions[a].extra)] as const)),
  ) as Record<Arm, string>;
  const correct = (await mark(q, answers)) as Record<Arm, boolean>;

  const ref = quotedAnswer(q, history, evidence);
  const tailFrom = history.length - full.folded.stats.tailMessages;
  return {
    id: q.question_id,
    type: q.question_type,
    abstain: abstains(q),
    question: q.question,
    reference: String(q.answer),
    chars: Object.fromEntries(ARMS.map((a) => [a, versions[a].context.length + versions[a].extra.length])) as Record<Arm, number>,
    answers,
    correct,
    quoted:
      ref === undefined
        ? undefined
        : Object.fromEntries(ARMS.map((a) => [a, loose(`${versions[a].context}\n${versions[a].extra}`).includes(ref)])),
    llmMs: s.ms,
    foldbackMs,
    evidenceInTail: evidence.some((i) => i >= tailFrom),
    texts: { llm, foldback: full.text, digest: small.text, brief },
  };
}

// ---------------------------------------------------------------- report

function signTest(a: number, b: number): number {
  const n = a + b;
  if (n === 0) return 1;
  let tail = 0;
  let coef = 1;
  for (let i = 0; i <= Math.min(a, b); i++) {
    if (i > 0) coef = (coef * (n - i + 1)) / i;
    tail += coef;
  }
  return Math.min(1, (2 * tail) / 2 ** n);
}

const pct = (a: number, b: number): string => (b === 0 ? 'n/a' : `${Math.round((100 * a) / b)}%`);
const median = (xs: number[]): number => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length === 0 ? NaN : s.length % 2 === 1 ? s[(s.length - 1) / 2]! : (s[s.length / 2 - 1]! + s[s.length / 2]!) / 2;
};

function report(rows: Row[], asked: number): Obj {
  console.log(`\n=== LongMemEval-S, ${SPLIT} split: ${rows.length} of ${asked} questions done; reader and judge ${DS.model} ===`);
  const summary: Obj = { questions: rows.length, asked, arms: {} };
  for (const a of ARMS) {
    const right = rows.filter((r) => r.correct[a]).length;
    const tokens = Math.round(rows.reduce((n, r) => n + r.chars[a], 0) / Math.max(1, rows.length) / 4);
    (summary.arms as Obj)[a] = { right, n: rows.length, tokens };
    console.log(`  ${LABEL[a].padEnd(28)} ${pct(right, rows.length).padStart(4)}  (${right}/${rows.length})   ${tokens} tokens`);
  }
  for (const [x, y] of [['brief', 'llm'], ['foldback', 'llm']] as const) {
    let both = 0;
    let onlyX = 0;
    let onlyY = 0;
    let neither = 0;
    for (const r of rows) {
      if (r.correct[x] && r.correct[y]) both++;
      else if (r.correct[x]) onlyX++;
      else if (r.correct[y]) onlyY++;
      else neither++;
    }
    const p = signTest(onlyX, onlyY);
    summary[`${x}VsLlm`] = { both, onlyFoldback: onlyX, onlyLlm: onlyY, neither, p };
    console.log(`  ${LABEL[x]} vs LLM summary: both right ${both}, only foldback ${onlyX}, only LLM ${onlyY}, neither ${neither} (sign test p = ${p.toFixed(3)})`);
  }
  console.log(`  by type:`);
  const byType: Obj = {};
  for (const t of TYPES) {
    const rs = rows.filter((r) => r.type === t);
    if (rs.length === 0) continue;
    byType[t] = Object.fromEntries(ARMS.map((a) => [a, rs.filter((r) => r.correct[a]).length]));
    (byType[t] as Obj).n = rs.length;
    console.log(`    ${t.padEnd(26)} n ${String(rs.length).padStart(2)}  ` + ARMS.map((a) => `${a} ${pct(rs.filter((r) => r.correct[a]).length, rs.length)}`).join('  '));
  }
  summary.byType = byType;
  const quoted = rows.filter((r) => r.quoted !== undefined);
  if (quoted.length > 0) {
    const line = ARMS.filter((a) => a !== 'none')
      .map((a) => `${a} ${pct(quoted.filter((r) => r.quoted![a] === true).length, quoted.length)}`)
      .join('  ');
    console.log(`  answer quoted in the chat (${quoted.length} questions): still in the version: ${line}`);
  }
  const llmMs = median(rows.map((r) => r.llmMs));
  const foldMs = median(rows.map((r) => r.foldbackMs));
  summary.llmMsMedian = llmMs;
  summary.foldbackMsMedian = foldMs;
  console.log(`  time to compact, median: LLM ${(llmMs / 1000).toFixed(1)} s, foldback ${foldMs.toFixed(0)} ms`);
  console.log(`  evidence inside foldback's kept tail: ${rows.filter((r) => r.evidenceInTail).length}; answers the judge sent no mark for (counted wrong): ${unmarked}`);
  return summary;
}

async function balance(): Promise<number | undefined> {
  try {
    const res = await fetch('https://api.deepseek.com/user/balance', { headers: { authorization: `Bearer ${DS.key}` } });
    const data = (await res.json()) as Obj;
    const info = Array.isArray(data.balance_infos) ? (data.balance_infos[0] as Obj) : undefined;
    return info !== undefined ? Number(info.total_balance) : undefined;
  } catch {
    return undefined;
  }
}

async function run(items: Item[]): Promise<void> {
  if (DS.key.length === 0) {
    console.error('Set DEEPSEEK_API_KEY.');
    process.exit(1);
  }
  if (!(MAX_USD > 0)) {
    console.error('Give a spend cap: --max-usd N.');
    process.exit(1);
  }
  const before = await balance();
  if (before === undefined || before - MAX_USD < RESERVE) {
    console.error(`DeepSeek balance $${before ?? '?'}: a cap of $${MAX_USD} would leave less than the $${RESERVE} reserve. Not starting.`);
    process.exit(1);
  }
  console.error(`${items.length} questions; balance $${before}; cap $${MAX_USD}; model ${DS.model}`);
  const started = performance.now();
  const rows: (Row | undefined)[] = new Array(items.length);
  const failed: { id: string; error: string }[] = [];
  let next = 0;
  let done = 0;
  const worker = async (): Promise<void> => {
    while (next < items.length && !capped) {
      const i = next++;
      const q = items[i]!;
      try {
        rows[i] = await runOne(q);
      } catch (e) {
        failed.push({ id: q.question_id, error: String(e).slice(0, 200) });
      }
      done++;
      console.error(`  ${done}/${items.length} ${q.question_id} (${q.question_type})${rows[i] === undefined ? ' FAILED' : ''}  spent $${paid.toFixed(2)}  ${((performance.now() - started) / 1000).toFixed(0)} s`);
    }
  };
  await Promise.all(Array.from({ length: AT_ONCE }, worker));
  const finished = rows.filter((r): r is Row => r !== undefined);
  const summary = report(finished, items.length);
  const after = await balance();
  const cost: Obj = { ...spend, cap: MAX_USD, capReached: capped };
  if (after !== undefined) cost.balanceUsed = Number((before - after).toFixed(2));
  console.log(`\nnot finished: ${failed.length}${failed.length > 0 ? ` (${failed.slice(0, 5).map((f) => `${f.id}: ${f.error}`).join('; ')})` : ''}`);
  console.log(`spend: ${JSON.stringify(cost)}`);
  mkdirSync(dirname(OUT), { recursive: true });
  writeFileSync(
    OUT,
    JSON.stringify({ model: DS.model, split: SPLIT, perType: PER_TYPE, briefShare: BRIEF_SHARE, summary, cost, failed, rows: finished }, null, 1),
  );
  console.error(`wrote ${OUT} in ${((performance.now() - started) / 1000).toFixed(0)} s`);
}

async function main(): Promise<void> {
  const items = load();
  // the free check unless a paid run is asked for by name
  if (args.includes('--run')) await run(items);
  else check(items);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
