/**
 * Live-model test: can a model answer what it needs to know to continue a
 * session from foldback's output as well as from an LLM-written summary of
 * the same size?
 *
 * Two kinds of case, both from Claude Code transcripts:
 *
 *   window    a stretch of a real session (about 50,000 tokens, starting at a
 *             request). The model under test writes the summary itself, timed.
 *             foldback then compacts the same stretch to the size of that summary.
 *   recorded  a compaction Claude Code recorded (exported by head-to-head.js
 *             --cases): its own summary plus the messages it kept, against
 *             foldback at the same size.
 *
 * For each case a model writes questions from the original text, each with a
 * short answer and a quote that must be found in the original (questions
 * whose quote is not there are dropped). The models under test then answer
 * the questions from each compacted version, and a judge that does not know
 * which version an answer came from marks it against the reference answer.
 *
 * Versions compared: the LLM summary, foldback, foldback with the recall tool,
 * the last N tokens, nothing at all, and (windows only) the full text.
 *
 * THIS SENDS TRANSCRIPT TEXT TO THE MODEL PROVIDERS. The default input is the
 * public transcripts that fetch-public.js downloads. Point it at your own
 * only if you are happy for them to leave your machine.
 *
 *   DEEPSEEK_API_KEY=... XAI_API_KEY=... node .build/bench/live.js
 *     [--root DIR] [--recorded DIR] [--windows N] [--window-tokens N]
 *     [--questions N] [--limit N] [--out FILE] [--cache DIR]
 *
 * Every model reply is cached on disk, so a rerun costs nothing and an
 * interrupted run picks up where it stopped.
 */
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { performance } from 'node:perf_hooks';
import { compact, estimateTokens, rebrief, recall, recallTool } from '../src/index.js';
import type { Archive } from '../src/index.js';
import { isObj, lastChars, loadCases, loose, nextStep, render, renderMessage } from './cases.js';
import type { Case, Obj } from './cases.js';

const args = process.argv.slice(2);
const arg = (name: string): string | undefined => {
  const i = args.indexOf(`--${name}`);
  return i !== -1 ? args[i + 1] : undefined;
};
const num = (name: string, fallback: number): number => (arg(name) !== undefined ? Number(arg(name)) : fallback);
const ROOT = arg('root') ?? join('bench', 'data', 'public');
const RECORDED = arg('recorded') ?? join('bench', 'data', 'cases');
const WINDOWS = num('windows', 8);
const WINDOW_TOKENS = num('window-tokens', 50_000);
const QUESTIONS = num('questions', 18);
const LIMIT = num('limit', Infinity);
const OUT = arg('out') ?? join('bench', 'results', 'live.json');
const CACHE = arg('cache') ?? join('bench', 'data', 'live-cache');
/** Questions for a recorded case are written from at most this much of the text before the compaction. */
/** Which versions to run: --arms llm,foldback,brief,llm1 (default: all but next, the next-step test, which gave no signal). */
const RUN = new Set((arg('arms') ?? 'full,llm,foldback,brief,llm1,recall,tail,none').split(',').map((x) => x.trim()));
/** The share of the size given to the brief written for each question; the digest gets the rest. */
const BRIEF_SHARE = num('brief-share', 0.4);
/** Stop sending new requests once this much has been spent in this run (cached replies cost nothing). */
const MAX_USD = num('max-usd', Infinity);
/** --offline: send nothing. Replies already on disk are used; what is missing is counted and reported. */
const OFFLINE = args.includes('--offline');
const SOURCE_TOKENS = 160_000;
const CHUNK_TOKENS = 80_000;
const RECALL_ROUNDS = 8;
const RECALL_CHARS = 4000;

// ---------------------------------------------------------------- providers

interface Provider {
  name: string;
  base: string;
  key: string;
  model: string;
  /** Requests in flight at once. */
  slots: number;
  noTemperature?: boolean;
  noJsonMode?: boolean;
}

const provider = (name: string, base: string, keyEnv: string, modelEnv: string, model: string): Provider | undefined => {
  const key = process.env[keyEnv];
  return key === undefined || key.length === 0
    ? undefined
    : { name, base, key, model: process.env[modelEnv] ?? model, slots: 5 };
};
const deepseek = provider('deepseek', 'https://api.deepseek.com', 'DEEPSEEK_API_KEY', 'DEEPSEEK_MODEL', 'deepseek-flash');
const grok = provider('grok', 'https://api.x.ai/v1', 'XAI_API_KEY', 'XAI_MODEL', 'grok-4.3');
const READERS = [deepseek, grok].filter((p): p is Provider => p !== undefined);
if (READERS.length === 0) {
  console.error('Set DEEPSEEK_API_KEY and/or XAI_API_KEY.');
  process.exit(1);
}
/** Writes the questions and marks the answers. One model for every case, so all versions are judged alike. */
const WRITER: Provider = grok ?? deepseek!;
const JUDGE: Provider =
  grok !== undefined ? { ...grok, model: process.env.XAI_JUDGE_MODEL ?? 'grok-4.20-0309-non-reasoning' } : deepseek!;

const spend: Record<string, { calls: number; cached: number; input: number; inputCached: number; output: number; usd: number }> = {};
/**
 * Dollars per million tokens, as measured on each provider in December 2026 and rounded up. They price a request
 * before it is sent, and a DeepSeek reply after it (xAI reports what each reply cost).
 */
const PRICE: Record<string, { input: number; cached: number; output: number }> = {
  grok: { input: 1.3, cached: 0.25, output: 2.6 },
  deepseek: { input: 0.15, cached: 0.03, output: 0.45 },
};
/** Dollars spent on replies that came back, and dollars held for requests still in flight. */
let paid = 0;
let held = 0;
/** With --offline: the requests that would have been sent, by provider and model. */
const unsent: Record<string, { calls: number; chars: number }> = {};
const running: Record<string, number> = {};
const waiting: Record<string, (() => void)[]> = {};

async function slot<T>(p: Provider, run: () => Promise<T>): Promise<T> {
  while ((running[p.name] ?? 0) >= p.slots) await new Promise<void>((ok) => (waiting[p.name] ??= []).push(ok));
  running[p.name] = (running[p.name] ?? 0) + 1;
  try {
    return await run();
  } finally {
    running[p.name]!--;
    waiting[p.name]?.shift()?.();
  }
}

interface Reply {
  message: Obj;
  usage: Obj;
  ms: number;
}

const sleep = (ms: number): Promise<void> => new Promise((ok) => setTimeout(ok, ms));

/** One chat completion. Replies are cached on disk by request, so nothing is paid for twice. */
async function chat(
  p: Provider,
  messages: Obj[],
  opts: { maxTokens: number; json?: boolean; tools?: Obj[] },
): Promise<Reply> {
  const body: Obj = { model: p.model, messages, max_tokens: opts.maxTokens };
  if (p.noTemperature !== true) body.temperature = 0;
  if (opts.json === true && p.noJsonMode !== true) body.response_format = { type: 'json_object' };
  if (opts.tools !== undefined) body.tools = opts.tools;
  const id = createHash('sha256').update(p.base + JSON.stringify({ model: p.model, messages, opts })).digest('hex');
  const file = join(CACHE, `${id}.json`);
  const tally = (spend[p.name] ??= { calls: 0, cached: 0, input: 0, inputCached: 0, output: 0, usd: 0 });
  if (existsSync(file)) {
    tally.cached++;
    return JSON.parse(readFileSync(file, 'utf8')) as Reply;
  }
  const size = JSON.stringify(messages).length;
  if (OFFLINE) {
    const m = (unsent[`${p.name} ${p.model}`] ??= { calls: 0, chars: 0 });
    m.calls++;
    m.chars += size;
    throw new Error('offline: this reply is not in the cache');
  }
  const price = PRICE[p.name] ?? PRICE.grok!;
  // the most this request can cost, held against the cap while it is in flight
  const hold = ((size / 3.5) * price.input + Math.min(opts.maxTokens, 2000) * price.output) / 1e6;
  return slot(p, async () => {
    if (paid + held + hold > MAX_USD) throw new Error(`spend cap of $${MAX_USD} reached`);
    held += hold;
    try {
    let lastError = '';
    for (let attempt = 0; attempt < 4; attempt++) {
      const t0 = performance.now();
      try {
        const res = await fetch(`${p.base}/chat/completions`, {
          method: 'POST',
          headers: { 'content-type': 'application/json', authorization: `Bearer ${p.key}` },
          body: JSON.stringify(body),
          signal: AbortSignal.timeout(900_000),
        });
        const text = await res.text();
        if (!res.ok) {
          lastError = `${res.status} ${text.slice(0, 300)}`;
          if (res.status === 400 || res.status === 422) {
            // a model that rejects an optional setting: drop it and try again
            if (/temperature/i.test(text) && body.temperature !== undefined) {
              p.noTemperature = true;
              delete body.temperature;
              continue;
            }
            if (/response_format|json/i.test(text) && body.response_format !== undefined) {
              p.noJsonMode = true;
              delete body.response_format;
              continue;
            }
            break;
          }
          if (res.status === 401 || res.status === 402 || res.status === 403) break;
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
        const details = isObj(usage.prompt_tokens_details) ? usage.prompt_tokens_details : {};
        tally.calls++;
        tally.input += Number(usage.prompt_tokens ?? 0);
        tally.inputCached += Number(usage.prompt_cache_hit_tokens ?? details.cached_tokens ?? 0);
        tally.output += Number(usage.completion_tokens ?? 0);
        const hit = Number(usage.prompt_cache_hit_tokens ?? details.cached_tokens ?? 0);
        const cost =
          usage.cost_in_usd_ticks !== undefined
            ? Number(usage.cost_in_usd_ticks) / 1e10
            : ((Number(usage.prompt_tokens ?? 0) - hit) * price.input + hit * price.cached + Number(usage.completion_tokens ?? 0) * price.output) / 1e6;
        tally.usd += cost;
        paid += cost;
        const reply: Reply = { message, usage, ms: performance.now() - t0 };
        mkdirSync(CACHE, { recursive: true });
        writeFileSync(file, JSON.stringify(reply));
        return reply;
      } catch (e) {
        lastError = String(e);
        await sleep(2000 * 2 ** attempt);
      }
    }
    throw new Error(`${p.name} ${p.model}: ${lastError}`);
    } finally {
      held -= hold;
    }
  });
}

/** The JSON object in a model reply, tolerating code fences and stray text around it. */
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

const SYSTEM = 'You are a careful software engineer. Follow the instructions at the end of the message exactly.';

async function askJson(p: Provider, user: string, maxTokens: number): Promise<{ data: Obj; ms: number }> {
  const messages: Obj[] = [
    { role: 'system', content: SYSTEM },
    { role: 'user', content: user },
  ];
  let r = await chat(p, messages, { maxTokens, json: true });
  let data = jsonOf(r.message);
  if (data === undefined) {
    // usually a thinking model that ran out of room before it answered
    r = await chat(p, messages, { maxTokens: maxTokens * 3, json: true });
    data = jsonOf(r.message);
  }
  if (data === undefined) throw new Error(`${p.name}: reply was not JSON`);
  return { data, ms: r.ms };
}

// ---------------------------------------------------------------- questions

interface Question {
  q: string;
  a: string;
  category: string;
  /** Where its evidence sits in the original, 0 (start) to 1 (end). */
  pos: number;
}

async function writeQuestions(c: Case): Promise<{ questions: Question[]; dropped: number }> {
  const chunks: unknown[][] = [[]];
  let total = 0;
  for (const m of c.source) {
    const t = estimateTokens(renderMessage(m));
    if (total + t > CHUNK_TOKENS && chunks[chunks.length - 1]!.length > 0) {
      chunks.push([]);
      total = 0;
    }
    chunks[chunks.length - 1]!.push(m);
    total += t;
  }
  const whole = loose(render(c.source));
  const questions: Question[] = [];
  let dropped = 0;
  const per = Math.ceil(QUESTIONS / chunks.length);
  await Promise.all(
    chunks.map(async (chunk) => {
      const { data } = await askJson(
        WRITER,
        `<transcript>\n${render(chunk)}\n</transcript>\n\n` +
          `The transcript above is a coding-agent session up to the point where its context has to be compacted. ` +
          `Someone will take the work over from a compacted version of it. Write ${per} questions that test whether they still know what they need to carry on.\n\n` +
          `Rules:\n` +
          `- Every answer is a short, specific fact stated in the transcript: a file path, a function or variable name, a command, a number or setting, an error and what fixed it, a decision and its reason, an instruction or preference the user gave, what was being worked on at the end, or what was still to do.\n` +
          `- Nothing that can be answered from general knowledge or from the question itself. No yes/no questions.\n` +
          `- Cover the whole transcript: about a third of the questions from its first third, a third from the middle, a third from the last third.\n` +
          `- Spread the questions over these categories: "request" (what the user asked for or insisted on), "file" (which file, and what was changed in it), "command" (how something was run or checked), "error" (what failed and how it was fixed), "decision" (what was chosen and why), "state" (what was done, in progress or still to do at the end).\n` +
          `- For each question give "evidence": 10 to 150 characters copied character for character from one line of the transcript, containing the answer.\n\n` +
          `Return only JSON: {"questions":[{"q":"...","a":"...","category":"...","evidence":"..."}]}`,
        6000,
      );
      for (const x of Array.isArray(data.questions) ? data.questions : []) {
        if (!isObj(x) || typeof x.q !== 'string' || typeof x.a !== 'string') continue;
        const ev = loose(String(x.evidence ?? ''));
        let at = ev.length >= 8 ? whole.indexOf(ev) : -1;
        // a quote the model did not copy exactly still counts when the answer itself is in the original
        if (at === -1 && loose(x.a).length >= 6) at = whole.indexOf(loose(x.a));
        if (at === -1) {
          dropped++;
          continue;
        }
        questions.push({ q: x.q, a: x.a, category: String(x.category ?? 'other'), pos: at / Math.max(1, whole.length) });
      }
    }),
  );
  questions.sort((a, b) => a.pos - b.pos || a.q.localeCompare(b.q));
  return { questions, dropped };
}

// ---------------------------------------------------------------- the versions and the readers

const SUMMARY_TASK =
  `The transcript above is a coding-agent session whose context window is full. Write the summary that will replace it. ` +
  `The agent will carry on the work with nothing but your summary, so keep everything it needs, and be exact: file paths, names, commands, numbers, error messages, and the user's own words for what they asked.\n\n` +
  `Use these sections:\n` +
  `1. What the user asked for and why\n2. Key technical concepts\n3. Files and code: each file that matters, what was done to it, and the snippets worth keeping\n` +
  `4. Errors met and how each was fixed\n5. Problems solved and still open\n6. Every message the user typed\n7. Tasks still to do\n` +
  `8. What was being worked on right at the end\n9. The next step\n\n` +
  `Write up to about 3,000 words. Return only the summary.`;

async function summarise(p: Provider, text: string): Promise<{ summary: string; ms: number }> {
  const messages: Obj[] = [
    { role: 'system', content: SYSTEM },
    { role: 'user', content: `<transcript>\n${text}\n</transcript>\n\n${SUMMARY_TASK}` },
  ];
  const r = await chat(p, messages, { maxTokens: 16_000 });
  const summary = typeof r.message.content === 'string' ? r.message.content.trim() : '';
  if (summary.length < 200) throw new Error(`${p.name}: no summary came back`);
  return {
    summary: `This session is being continued from an earlier conversation that ran out of context. Summary of that conversation:\n\n${summary}`,
    ms: r.ms,
  };
}

const READ_TASK =
  `You are taking over a coding-agent session from a colleague. The context above is all you have about the session so far. ` +
  `Answer each question from it with a short, specific answer: a path, a name, a command, a number, or one sentence. ` +
  `If the context does not hold the answer, answer exactly "unknown". Do not guess.`;

const questionList = (qs: Question[]): string => qs.map((q, i) => `${i + 1}. ${q.q}`).join('\n');
const answerShape = (n: number): string => `Return only JSON: {"answers":["...", ...]} with exactly ${n} answers, in the order of the questions.`;

/** Replies that did not hold exactly one answer per question. */
let miscounted = 0;

function answersOf(data: Obj | undefined, n: number): string[] {
  const raw = data !== undefined && Array.isArray(data.answers) ? data.answers : [];
  if (raw.length !== n) miscounted++;
  const out: string[] = [];
  for (let i = 0; i < n; i++) out.push(typeof raw[i] === 'string' ? (raw[i] as string) : raw[i] === undefined ? 'unknown' : JSON.stringify(raw[i]));
  return out;
}

async function read(p: Provider, context: string, qs: Question[]): Promise<string[]> {
  const { data } = await askJson(
    p,
    `<context>\n${context}\n</context>\n\n${READ_TASK}\n\nQuestions:\n${questionList(qs)}\n\n${answerShape(qs.length)}`,
    6000,
  );
  return answersOf(data, qs.length);
}

const READ_ONE_TASK =
  `You are taking over a coding-agent session from a colleague. The context above is what you have about the session so far; ` +
  `a block of lines quoted from earlier in the session may follow below. ` +
  `Answer the question from them with a short, specific answer: a path, a name, a command, a number, or one sentence. ` +
  `If they do not hold the answer, answer exactly "unknown". Do not guess.`;

/**
 * One request per question. The context comes first and is the same for every
 * question of a case, so the provider's prompt cache holds it; `extra` (the
 * brief written for that question) sits between it and the question.
 */
async function readEach(p: Provider, context: string, qs: Question[], extra: (q: Question) => string): Promise<string[]> {
  const one = async (q: Question): Promise<string> => {
    const e = extra(q);
    const { data } = await askJson(
      p,
      `<context>\n${context}\n</context>\n\n${READ_ONE_TASK}\n\n${e.length > 0 ? e + '\n\n' : ''}Question: ${q.q}\n\nReturn only JSON: {"answer":"..."}`,
      3000,
    );
    const a = data.answer;
    return typeof a === 'string' ? a : a === undefined ? 'unknown' : JSON.stringify(a);
  };
  if (qs.length === 0) return [];
  // the first request fills the cache, the rest can then share it
  const first = await one(qs[0]!);
  const rest = await Promise.all(qs.slice(1).map(one));
  return [first, ...rest];
}

async function proposeNext(p: Provider, context: string, extra: string, user: string): Promise<{ action: string; score: number }> {
  const { data } = await askJson(
    p,
    `<context>\n${context}\n</context>\n\nYou are the coding agent of this session. The context above is what you have of the session so far` +
      `${extra.length > 0 ? '; lines quoted from earlier in the session follow below' : ''}.\n\n${extra.length > 0 ? extra + '\n\n' : ''}` +
      (user.length > 0 ? `This message now comes in:\n<message>\n${user}\n</message>\n\n` : 'The session carries on with no new message.\n\n') +
      `State the very next thing you do: the one tool call you make first (which tool, and its exact input: the command, the file path, the edit) or, if no tool is needed, the reply you give. ` +
      `Return only JSON: {"action":"...","why":"..."}`,
    3000,
  );
  const action = `${typeof data.action === 'string' ? data.action : JSON.stringify(data.action ?? '')} (${typeof data.why === 'string' ? data.why : ''})`;
  return { action, score: 0 };
}

async function judgeNext(real: string, action: string): Promise<number> {
  const { data } = await askJson(
    JUDGE,
    `A coding-agent session reached a point and then did this next (the real continuation):\n<real>\n${real}\n</real>\n\n` +
      `Another agent, given only a compacted version of the session, proposed this as its next step:\n<proposed>\n${action}\n</proposed>\n\n` +
      `Does the proposal do the same thing as the real first step: the same target (file, command, system or topic) and the same intent? ` +
      `Return only JSON: {"match":"yes"} or {"match":"partly"} or {"match":"no"}`,
    300,
  );
  return data.match === 'yes' ? 1 : data.match === 'partly' ? 0.5 : 0;
}

/** The same, with the recall tool: the model may read back what was cut before it answers. */
async function readWithRecall(
  p: Provider,
  context: string,
  qs: Question[],
  archive: Archive,
): Promise<{ answers: string[]; calls: number; chars: number; lookups: string[] }> {
  const messages: Obj[] = [
    { role: 'system', content: SYSTEM },
    {
      role: 'user',
      content:
        `<context>\n${context}\n</context>\n\n` +
        `You are taking over a coding-agent session from a colleague. The context above is a compacted version of the session so far. ` +
        `You also have the recall tool, which reads the original conversation: pass a ref from the context (such as t12 or m340.2), or a search query (a file name, a function name, part of an error message, a distinctive phrase).\n\n` +
        `Answer each question with a short, specific answer: a path, a name, a command, a number, or one sentence. ` +
        `For every question the context does not answer, use recall before you answer. You may make several calls at once, and look again with other words if a search misses. ` +
        `Answer "unknown" only when recall did not find it either. Do not guess.\n\n` +
        `Questions:\n${questionList(qs)}\n\nWhen you have finished looking things up: ${answerShape(qs.length)}`,
    },
  ];
  const lookups: string[] = [];
  const tools = [recallTool('openai')];
  let calls = 0;
  let chars = 0;
  for (let round = 0; round <= RECALL_ROUNDS; round++) {
    const last = round === RECALL_ROUNDS;
    if (last) messages.push({ role: 'user', content: `No more lookups. ${answerShape(qs.length)}` });
    const r = await chat(p, messages, last ? { maxTokens: 8000 } : { maxTokens: 8000, tools });
    const asked = Array.isArray(r.message.tool_calls) ? (r.message.tool_calls as Obj[]) : [];
    if (asked.length === 0 || last) return { answers: answersOf(jsonOf(r.message), qs.length), calls, chars, lookups };
    messages.push(r.message);
    for (const call of asked) {
      const fn = isObj(call.function) ? call.function : {};
      let input: Obj = {};
      try {
        const parsed: unknown = JSON.parse(String(fn.arguments ?? '{}'));
        if (isObj(parsed)) input = parsed;
      } catch {
        // an unreadable call gets the tool's own error text back
      }
      const text = recall(archive, { ...input, maxChars: RECALL_CHARS });
      calls++;
      chars += text.length;
      lookups.push(`${JSON.stringify(input)} -> ${text.slice(0, 60).replace(/\s+/g, ' ')}`);
      messages.push({ role: 'tool', tool_call_id: String(call.id), content: text });
    }
  }
  return { answers: answersOf(undefined, qs.length), calls, chars, lookups };
}

/** Answers that need no judge: "unknown" is wrong, and an answer that contains the reference word for word is right. */
function plainGrade(reference: string, answer: string): boolean | undefined {
  const a = loose(answer).replace(/[.!]+$/, '');
  const r = loose(reference).replace(/[.!]+$/, '');
  if (a.length === 0 || a === 'unknown') return false;
  if (r.length >= 3 && a.includes(r)) return true;
  return undefined;
}

/** Answers the judge sent no mark back for. They count as wrong. */
let unmarked = 0;

/**
 * Marks a case. The answers of every reader and every version to one question
 * go to the judge in a single request, each distinct answer once and with no
 * version names, so the same answer always gets the same mark.
 */
async function markCase(out: CaseResult): Promise<void> {
  const cells: ArmResult[] = [];
  for (const arms of Object.values(out.arms)) for (const x of Object.values(arms)) if (x.error === undefined) cells.push(x);
  if (cells.length === 0) return;
  try {
    const marks = await Promise.all(
      out.questions.map(async (q, i) => {
        const mark = new Map<string, boolean>();
        const open = new Map<string, string>();
        for (const x of cells) {
          const answer = x.answers[i] ?? 'unknown';
          const key = loose(answer);
          if (mark.has(key) || open.has(key)) continue;
          const plain = plainGrade(q.a, answer);
          if (plain === undefined) open.set(key, answer);
          else mark.set(key, plain);
        }
        if (open.size === 0) return mark;
        const keys = [...open.keys()].sort();
        const items = keys.map((k, n) => ({ n: n + 1, answer: open.get(k) }));
        const { data } = await askJson(
          JUDGE,
          `Question: ${q.q}\nReference answer: ${q.a}\n\nAnswers to mark:\n${JSON.stringify(items, null, 1)}\n\n` +
            `Mark each answer against the reference. An answer is correct only if it states the same specific fact as the reference: the same file, name, command, number or decision. ` +
            `Extra detail does not matter. An answer that is vague, partial or different is incorrect.\n\n` +
            `Return only JSON: {"grades":[{"n":1,"correct":true or false}, ...]} with one entry for each of the ${items.length} answers.`,
          2000,
        );
        for (const g of Array.isArray(data.grades) ? data.grades : []) {
          if (!isObj(g)) continue;
          const k = keys[Number(g.n) - 1];
          if (k !== undefined) mark.set(k, g.correct === true || g.correct === 'true');
        }
        for (const k of keys) {
          if (mark.has(k)) continue;
          unmarked++;
          mark.set(k, false);
        }
        return mark;
      }),
    );
    for (const x of cells) x.grades = out.questions.map((_, i) => marks[i]!.get(loose(x.answers[i] ?? 'unknown')) === true);
  } catch (e) {
    for (const x of cells) x.error = `not marked: ${String(e).slice(0, 200)}`;
  }
}

/** A check that needs no model: every specific token of the reference appears in the answer. `undefined` when the reference has none. */
function ruleCheck(reference: string, answer: string): boolean | undefined {
  const tokens = (reference.match(/[A-Za-z0-9_./-]{3,}/g) ?? [])
    .map((t) => t.replace(/^[./-]+|[./-]+$/g, '').toLowerCase())
    .filter((t) => t.length >= 3 && (/\d/.test(t) || /[._/-]/.test(t) || t.length >= 9));
  if (tokens.length === 0) return undefined;
  const a = answer.toLowerCase();
  return tokens.every((t) => a.includes(t));
}

// ---------------------------------------------------------------- one case

interface ArmResult {
  chars: number;
  answers: string[];
  grades: boolean[];
  rule: (boolean | undefined)[];
  error?: string;
  recallCalls?: number;
  recallChars?: number;
  lookups?: string[];
}

interface CaseResult {
  id: string;
  kind: 'window' | 'recorded';
  sourceTokens: number;
  historyTokens: number;
  questions: Question[];
  dropped: number;
  /** By reader, then by version. */
  arms: Record<string, Record<string, ArmResult>>;
  llmMs: Record<string, number>;
  foldbackMs: Record<string, number>;
  /** By reader: the two compacted versions as the reader saw them, to read side by side. */
  texts: Record<string, { llm: string; foldback: string; brief?: string }>;
  /** By reader: the next-step test. What each version proposed to do next, scored against what the session did (1 same, 0.5 partly, 0 no). */
  next?: Record<string, { real: string; user: string; llm?: { action: string; score: number }; foldback?: { action: string; score: number }; error?: string }>;
}

async function runCase(c: Case): Promise<CaseResult> {
  const sourceText = render(c.source);
  const historyText = c.source === c.history ? sourceText : render(c.history);
  const { questions, dropped } = await writeQuestions(c);
  const out: CaseResult = {
    id: c.id,
    kind: c.kind,
    sourceTokens: estimateTokens(sourceText),
    historyTokens: estimateTokens(historyText),
    questions,
    dropped,
    arms: {},
    llmMs: {},
    foldbackMs: {},
    texts: {},
  };
  if (questions.length === 0) return out;

  await Promise.all(
    READERS.map(async (p) => {
      const arms: Record<string, ArmResult> = (out.arms[p.name] = {});
      const failed = (e: unknown): ArmResult => ({ chars: 0, answers: [], grades: [], rule: [], error: String(e).slice(0, 300) });
      const scored = async (context: string, answers: string[], extra: Partial<ArmResult> = {}): Promise<ArmResult> => ({
        chars: context.length,
        answers,
        grades: [], // filled by markCase once every version has answered
        rule: questions.map((q, i) => ruleCheck(q.a, answers[i]!)),
        ...extra,
      });
      const arm = async (name: string, context: string): Promise<void> => {
        try {
          arms[name] = await scored(context, await read(p, context, questions));
        } catch (e) {
          arms[name] = failed(e);
        }
      };

      // the LLM's version: Claude Code's own for a recorded case, this model's summary for a window
      let llm: string;
      if (c.claude !== undefined) {
        llm = c.claude;
        out.llmMs[p.name] = c.claudeMs ?? NaN;
      } else {
        try {
          const s = await summarise(p, sourceText);
          llm = s.summary;
          out.llmMs[p.name] = s.ms;
        } catch (e) {
          arms.llm = failed(e);
          return;
        }
      }

      // foldback at the same size: never more text than the LLM's version
      let ms = 0;
      const foldAt = (share: number): { folded: ReturnType<typeof compact>; text: string } => {
        let budget = Math.floor(estimateTokens(llm) * share);
        let folded = compact(c.history, { budget });
        let text = render(folded.messages);
        for (let round = 0; round < 8; round++) {
          const t0 = performance.now();
          folded = compact(c.history, { budget });
          ms = performance.now() - t0;
          text = render(folded.messages);
          if (text.length <= llm.length * share) break;
          budget = Math.floor(budget * 0.96);
        }
        return { folded, text };
      };
      // the digest with a brief per question: together never more text than the LLM's version
      const small = foldAt(1 - BRIEF_SHARE);
      const briefTokens = Math.floor(estimateTokens(llm) * BRIEF_SHARE);
      const briefFor = (text: string): string => rebrief(small.folded.archive, text, { maxTokens: briefTokens, visible: small.text });
      const { folded, text: foldedText } = foldAt(1);
      out.foldbackMs[p.name] = ms;
      out.texts[p.name] = { llm, foldback: foldedText, brief: small.text };

      const work: Promise<void>[] = [];
      if (RUN.has('llm')) work.push(arm('llm', llm));
      if (RUN.has('foldback')) work.push(arm('foldback', foldedText));
      if (RUN.has('tail')) work.push(arm('tail', lastChars(historyText, llm.length)));
      if (RUN.has('none')) work.push(arm('none', '(nothing)'));
      if (RUN.has('recall')) {
        work.push(
          (async () => {
            try {
              const r = await readWithRecall(p, foldedText, questions, folded.archive);
              arms.recall = await scored(foldedText, r.answers, { recallCalls: r.calls, recallChars: r.chars, lookups: r.lookups });
            } catch (e) {
              arms.recall = failed(e);
            }
          })(),
        );
      }
      if (RUN.has('llm1')) {
        work.push(
          (async () => {
            try {
              arms.llm1 = await scored(llm, await readEach(p, llm, questions, () => ''));
            } catch (e) {
              arms.llm1 = failed(e);
            }
          })(),
        );
      }
      if (RUN.has('brief')) {
        work.push(
          (async () => {
            try {
              let briefChars = 0;
              const answers = await readEach(p, small.text, questions, (q) => {
                const b = briefFor(q.q);
                briefChars += b.length;
                return b;
              });
              const r = await scored(small.text, answers);
              r.chars = small.text.length + Math.round(briefChars / questions.length);
              arms.brief = r;
            } catch (e) {
              arms.brief = failed(e);
            }
          })(),
        );
      }
      if (RUN.has('next')) {
        const step = nextStep(c);
        if (step !== undefined) {
          work.push(
            (async () => {
              const row: NonNullable<CaseResult['next']>[string] = { real: step.real.slice(0, 600), user: step.user.slice(0, 300) };
              (out.next ??= {})[p.name] = row;
              try {
                // with a new message the digest shares its room with a brief for that message; without one it has all of it
                const b = step.user.length > 0 ? briefFor(step.user) : '';
                const [l, f] = await Promise.all([
                  proposeNext(p, llm, '', step.user),
                  proposeNext(p, b.length > 0 ? small.text : foldedText, b, step.user),
                ]);
                const [ls, fs] = await Promise.all([judgeNext(step.real, l.action), judgeNext(step.real, f.action)]);
                row.llm = { action: l.action.slice(0, 500), score: ls };
                row.foldback = { action: f.action.slice(0, 500), score: fs };
              } catch (e) {
                row.error = String(e).slice(0, 300);
              }
            })(),
          );
        }
      }
      if (c.kind === 'window' && RUN.has('full')) work.push(arm('full', sourceText));
      await Promise.all(work);
    }),
  );
  await markCase(out);
  return out;
}

// ---------------------------------------------------------------- report

const pct = (a: number, b: number): string => (b === 0 ? 'n/a' : `${((100 * a) / b).toFixed(1)}%`);
const median = (xs: number[]): number => {
  const s = xs.filter((x) => Number.isFinite(x)).sort((a, b) => a - b);
  return s.length === 0 ? NaN : s.length % 2 === 1 ? s[(s.length - 1) / 2]! : (s[s.length / 2 - 1]! + s[s.length / 2]!) / 2;
};

/** Two-sided sign test on the questions only one of two versions got right. */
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

const ARMS = ['full', 'llm', 'llm1', 'foldback', 'brief', 'recall', 'tail', 'none'];
const ARM_LABEL: Record<string, string> = {
  full: 'full text (ceiling)',
  llm: 'LLM summary',
  llm1: 'LLM summary, one q each',
  foldback: 'foldback',
  brief: 'foldback + brief',
  recall: 'foldback + recall',
  tail: 'last N tokens',
  none: 'no context (floor)',
};

function report(results: CaseResult[]): Obj {
  const summary: Obj = {};
  for (const kind of ['window', 'recorded'] as const) {
    const rs = results.filter((r) => r.kind === kind && r.questions.length > 0);
    if (rs.length === 0) continue;
    const nQ = rs.reduce((a, r) => a + r.questions.length, 0);
    console.log(
      `\n=== ${kind === 'window' ? 'windows: the model under test wrote the summary' : "recorded: Claude Code's own compaction"} ` +
        `(${rs.length} cases, ${nQ} questions, median ${Math.round(median(rs.map((r) => r.historyTokens)))} tokens before) ===`,
    );
    const block: Obj = { cases: rs.length, questions: nQ, readers: {} };
    for (const p of READERS) {
      const row: Obj = {};
      console.log(`reader ${p.name} (${p.model})`);
      for (const a of ARMS) {
        let right = 0;
        let n = 0;
        let ruleRight = 0;
        let ruleN = 0;
        let chars = 0;
        let cases = 0;
        let errors = 0;
        let calls = 0;
        let readBack = 0;
        for (const r of rs) {
          const x = r.arms[p.name]?.[a];
          if (x === undefined) continue;
          if (x.error !== undefined) {
            errors++;
            continue;
          }
          cases++;
          chars += x.chars;
          calls += x.recallCalls ?? 0;
          readBack += x.recallChars ?? 0;
          for (let i = 0; i < x.grades.length; i++) {
            n++;
            if (x.grades[i] === true) right++;
            if (x.rule[i] !== undefined) {
              ruleN++;
              if (x.rule[i] === true) ruleRight++;
            }
          }
        }
        if (cases === 0 && errors === 0) continue;
        row[a] = {
          right,
          n,
          ruleRight,
          ruleN,
          meanChars: cases > 0 ? Math.round(chars / cases) : 0,
          errors,
          recallCallsPerCase: cases > 0 ? calls / cases : 0,
          recallTokensPerCase: cases > 0 ? Math.round(readBack / cases / 4) : 0,
        };
        console.log(
          `  ${ARM_LABEL[a]!.padEnd(22)} ${pct(right, n).padStart(6)}  (${right}/${n})   rule check ${pct(ruleRight, ruleN).padStart(6)}   ` +
            `${cases > 0 ? Math.round(chars / cases / 4) : 0} tokens${a === 'recall' && cases > 0 ? `, ${(calls / cases).toFixed(1)} lookups and ${Math.round(readBack / cases / 4)} tokens read back a case` : ''}${errors > 0 ? `, ${errors} failed` : ''}`,
        );
      }
      // the same questions, foldback against the LLM's version
      for (const [other, base] of [['foldback', 'llm'], ['recall', 'llm'], ['brief', 'llm'], ['brief', 'llm1']] as const) {
        let both = 0;
        let onlyF = 0;
        let onlyL = 0;
        let neither = 0;
        for (const r of rs) {
          const f = r.arms[p.name]?.[other];
          const l = r.arms[p.name]?.[base];
          if (f === undefined || l === undefined || f.error !== undefined || l.error !== undefined) continue;
          for (let i = 0; i < r.questions.length; i++) {
            if (f.grades[i] === true && l.grades[i] === true) both++;
            else if (f.grades[i] === true) onlyF++;
            else if (l.grades[i] === true) onlyL++;
            else neither++;
          }
        }
        if (both + onlyF + onlyL + neither === 0) continue;
        const pv = signTest(onlyF, onlyL);
        row[`${other}Vs${base === 'llm' ? 'Llm' : 'Llm1'}`] = { both, onlyFoldback: onlyF, onlyLlm: onlyL, neither, p: pv };
        console.log(
          `  ${ARM_LABEL[other]} vs ${ARM_LABEL[base]}: both right ${both}, only foldback ${onlyF}, only LLM ${onlyL}, neither ${neither} (sign test p = ${pv.toFixed(3)})`,
        );
      }
      // by where the answer sat in the original
      const parts = ['early', 'middle', 'late'];
      const byPart: Obj = {};
      for (const a of ['llm', 'llm1', 'foldback', 'brief', 'recall', 'tail']) {
        if (!rs.some((r) => r.arms[p.name]?.[a] !== undefined)) continue;
        const cells = parts.map(() => [0, 0]);
        for (const r of rs) {
          const x = r.arms[p.name]?.[a];
          if (x === undefined || x.error !== undefined) continue;
          r.questions.forEach((q, i) => {
            const cell = cells[q.pos < 1 / 3 ? 0 : q.pos < 2 / 3 ? 1 : 2]!;
            cell[1]!++;
            if (x.grades[i] === true) cell[0]!++;
          });
        }
        byPart[a] = Object.fromEntries(parts.map((name, k) => [name, { right: cells[k]![0], n: cells[k]![1] }]));
        console.log(`  ${ARM_LABEL[a]!.padEnd(22)} ` + parts.map((name, k) => `${name} ${pct(cells[k]![0]!, cells[k]![1]!)} (${cells[k]![1]})`).join('   '));
      }
      row.byPart = byPart;
      // by what the question was about
      const kinds = ['request', 'file', 'command', 'error', 'decision', 'state'];
      const byCategory: Obj = {};
      for (const a of ['llm', 'llm1', 'foldback', 'brief', 'recall']) {
        if (!rs.some((r) => r.arms[p.name]?.[a] !== undefined)) continue;
        const cells = kinds.map(() => [0, 0]);
        for (const r of rs) {
          const x = r.arms[p.name]?.[a];
          if (x === undefined || x.error !== undefined) continue;
          r.questions.forEach((q, i) => {
            const cell = cells[kinds.indexOf(q.category.toLowerCase().trim())];
            if (cell === undefined) return;
            cell[1]!++;
            if (x.grades[i] === true) cell[0]!++;
          });
        }
        byCategory[a] = Object.fromEntries(kinds.map((name, k) => [name, { right: cells[k]![0], n: cells[k]![1] }]));
        console.log(`  ${ARM_LABEL[a]!.padEnd(22)} ` + kinds.map((name, k) => `${name} ${pct(cells[k]![0]!, cells[k]![1]!)} (${cells[k]![1]})`).join('  '));
      }
      row.byCategory = byCategory;
      const llmMs = median(rs.map((r) => r.llmMs[p.name] ?? NaN).filter((x) => x > 0));
      const foldMs = median(rs.map((r) => r.foldbackMs[p.name] ?? NaN));
      row.llmMsMedian = llmMs;
      row.foldbackMsMedian = foldMs;
      console.log(`  time to compact, median: LLM ${(llmMs / 1000).toFixed(1)} s, foldback ${foldMs.toFixed(1)} ms`);
      // the next-step test: did each version lead the model to do what the session really did next?
      const steps = rs.map((r) => r.next?.[p.name]).filter((x): x is NonNullable<typeof x> => x !== undefined && x.llm !== undefined && x.foldback !== undefined);
      if (steps.length > 0) {
        const sum = (k: 'llm' | 'foldback'): number => steps.reduce((a, x) => a + x[k]!.score, 0);
        row.next = { cases: steps.length, llm: sum('llm'), foldback: sum('foldback'), withUserMessage: steps.filter((x) => x.user.length > 0).length };
        console.log(
          `  next step matches what the session did (${steps.length} cases, 1 = same, 0.5 = partly): LLM summary ${sum('llm').toFixed(1)}, foldback ${sum('foldback').toFixed(1)}`,
        );
      }
      (block.readers as Obj)[p.name] = row;
    }
    summary[kind] = block;
  }
  return summary;
}

async function deepseekBalance(): Promise<number | undefined> {
  if (deepseek === undefined) return undefined;
  try {
    const res = await fetch('https://api.deepseek.com/user/balance', { headers: { authorization: `Bearer ${deepseek.key}` } });
    const data = (await res.json()) as Obj;
    const info = Array.isArray(data.balance_infos) ? (data.balance_infos[0] as Obj) : undefined;
    return info !== undefined ? Number(info.total_balance) : undefined;
  } catch {
    return undefined;
  }
}

async function main(): Promise<void> {
  const cases = loadCases({ root: ROOT, recorded: RECORDED, windows: WINDOWS, windowTokens: WINDOW_TOKENS, sourceTokens: SOURCE_TOKENS }).slice(0, LIMIT);
  console.error(
    `${cases.filter((c) => c.kind === 'window').length} windows and ${cases.filter((c) => c.kind === 'recorded').length} recorded compactions; ` +
      `readers: ${READERS.map((p) => `${p.name} ${p.model}`).join(', ')}; questions by ${WRITER.model}; judge ${JUDGE.model}`,
  );
  const before = OFFLINE ? undefined : await deepseekBalance();
  const started = performance.now();
  let done = 0;
  const results = await Promise.all(
    cases.map(async (c) => {
      const r = await runCase(c);
      console.error(`  ${++done}/${cases.length} ${c.id}: ${r.questions.length} questions (${r.dropped} dropped), ${((performance.now() - started) / 1000).toFixed(0)} s`);
      return r;
    }),
  );
  const summary = report(results);
  const after = OFFLINE ? undefined : await deepseekBalance();
  const cost: Obj = { ...spend };
  if (before !== undefined && after !== undefined) cost.deepseekBalanceUsed = Number((before - after).toFixed(2));
  console.log(`\nreplies without exactly one answer per question: ${miscounted}; answers the judge sent no mark for (counted wrong): ${unmarked}`);
  if (OFFLINE) console.log(`not in the cache, so not sent: ${JSON.stringify(unsent)}`);
  console.log(`spend: ${JSON.stringify(cost)}`);
  mkdirSync(dirname(OUT), { recursive: true });
  writeFileSync(
    OUT,
    JSON.stringify(
      {
        readers: READERS.map((p) => ({ name: p.name, model: p.model })),
        writer: WRITER.model,
        judge: JUDGE.model,
        settings: { windows: WINDOWS, windowTokens: WINDOW_TOKENS, questions: QUESTIONS, briefShare: BRIEF_SHARE, arms: [...RUN] },
        summary,
        cost,
        cases: results,
      },
      null,
      1,
    ),
  );
  console.error(`wrote ${OUT} in ${((performance.now() - started) / 1000).toFixed(0)} s`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
