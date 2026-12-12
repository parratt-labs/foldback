/**
 * Live check of the three framework adapters: a real model, at its real
 * context window, on a conversation bigger than that window.
 *
 *   DEEPSEEK_API_KEY=... XAI_API_KEY=... npm run bench:adapters
 *
 * The conversation is the nine public Claude Code sessions in bench/data/fresh
 * and bench/data/public, one after another. Nothing else is sent. The question
 * at the end asks about the start of the first session, which every adapter
 * has folded away by then, so the model has to get it from the digest, the
 * brief or the recall tool.
 *
 * Flags: --providers deepseek,grok  --adapters ai-sdk,langchain,openai-agents  --max-usd 12  --window 1048576
 */
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseClaudeCode } from '../src/claude-code.js';
import { defaultHumanText } from '../src/index.js';
import { foldback as aiSdkFoldback } from '../src/ai-sdk.js';
import { foldback as langchainFoldback } from '../src/langchain.js';
import { foldback as agentsFoldback } from '../src/openai-agents.js';
import { toAgents, toAiSdk } from '../test/convert.js';

type Obj = Record<string, unknown>;

// DeepSeek Flash's context window, from its /models listing. --window for a cheap trial run.
const WINDOW = Number(process.argv.includes('--window') ? process.argv[process.argv.indexOf('--window') + 1] : 1_048_576);
const FIRST = 'bench/data/public/-home-me/0a3c90e0-cd2d-41f9-80e2-f6de188257ae.jsonl';
const ROOTS = ['bench/data/public', 'bench/data/fresh'];
const SYSTEM = 'You are a coding assistant continuing a long working session with the user. Answer from the conversation.';
// The sessions' own tools are offered too, as a real agent continuing them would have them. They cannot run here.
const UNAVAILABLE = 'Error: this tool is not available right now.';
const toolNames = (chat: readonly Obj[]): string[] => {
  const names = new Set<string>();
  for (const m of chat) for (const c of (m.tool_calls as Obj[] | undefined) ?? []) names.add(String((c.function as Obj).name));
  names.delete('recall');
  return [...names].filter((n) => /^[A-Za-z0-9_-]{1,64}$/.test(n)).sort();
};
const ANY_INPUT = { type: 'object', properties: {}, additionalProperties: true } as const;

const arg = (name: string, fallback: string): string => {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 && process.argv[i + 1] !== undefined ? process.argv[i + 1]! : fallback;
};

interface Provider {
  name: string;
  base: string;
  key: string;
  model: string;
  /** USD per million tokens: uncached input, cached input, output. */
  price: (promptTokens: number) => [number, number, number];
}

const PROVIDERS: Provider[] = [];
if (process.env.DEEPSEEK_API_KEY) {
  PROVIDERS.push({ name: 'deepseek', base: 'https://api.deepseek.com', key: process.env.DEEPSEEK_API_KEY, model: 'deepseek-flash', price: () => [0.15, 0.03, 0.45] });
}
if (process.env.XAI_API_KEY) {
  // grok-4.3 from xAI's /v1/language-models: the long-context price applies past 200k prompt tokens
  PROVIDERS.push({
    name: 'grok',
    base: 'https://api.x.ai/v1',
    key: process.env.XAI_API_KEY,
    model: 'grok-4.3',
    price: (p) => (p > 200_000 ? [2.5, 0.4, 5] : [1.25, 0.2, 2.5]),
  });
}

// ---------------------------------------------------------------- the conversation

const blocksOf = (m: Obj): Obj[] => (typeof m.content === 'string' ? [{ type: 'text', text: m.content }] : ((m.content as Obj[]) ?? []));

function resultText(b: Obj): string {
  const c = b.content;
  if (typeof c === 'string') return c;
  if (!Array.isArray(c)) return '';
  return (c as Obj[]).map((p) => (p.type === 'text' ? String(p.text ?? '') : p.type === 'image' ? '[image]' : '')).join('\n');
}

/** Anthropic messages to OpenAI Chat Completions: text only, every tool call answered. */
function toChat(messages: readonly Obj[]): Obj[] {
  const out: Obj[] = [];
  for (const m of messages) {
    const blocks = blocksOf(m);
    if (m.role === 'assistant') {
      const text = blocks.filter((b) => b.type === 'text').map((b) => String(b.text ?? '')).join('\n').trim();
      const calls = blocks
        .filter((b) => b.type === 'tool_use')
        .map((b) => ({ id: String(b.id), type: 'function', function: { name: String(b.name), arguments: JSON.stringify(b.input ?? {}) } }));
      if (text === '' && calls.length === 0) continue;
      out.push(calls.length > 0 ? { role: 'assistant', content: text === '' ? null : text, tool_calls: calls } : { role: 'assistant', content: text });
    } else if (m.role === 'user') {
      for (const b of blocks) if (b.type === 'tool_result') out.push({ role: 'tool', tool_call_id: String(b.tool_use_id), content: resultText(b) || '(empty)' });
      const text = blocks
        .map((b) => (b.type === 'text' ? String(b.text ?? '') : b.type === 'image' ? '[image]' : ''))
        .filter((t) => t !== '')
        .join('\n')
        .trim();
      if (text !== '') out.push({ role: 'user', content: text });
    }
  }
  // Keep a call only with its result right after it, and a result only after its call.
  const paired: Obj[] = [];
  for (let i = 0; i < out.length; i++) {
    const m = out[i]!;
    if (m.role === 'tool') continue;
    if (m.role !== 'assistant' || m.tool_calls === undefined) {
      paired.push(m);
      continue;
    }
    const results: Obj[] = [];
    let j = i + 1;
    while (j < out.length && out[j]!.role === 'tool') results.push(out[j++]!);
    const answered = new Set(results.map((r) => r.tool_call_id));
    const calls = (m.tool_calls as Obj[]).filter((c) => answered.has(c.id));
    const ids = new Set(calls.map((c) => c.id));
    if (calls.length > 0) paired.push({ ...m, tool_calls: calls }, ...results.filter((r) => ids.has(r.tool_call_id)));
    else if (typeof m.content === 'string') paired.push({ role: 'assistant', content: m.content });
    i = j - 1;
  }
  return paired;
}

function sessions(): string[] {
  const files: string[] = [FIRST];
  for (const root of ROOTS) {
    for (const who of readdirSync(root).sort()) {
      for (const f of readdirSync(join(root, who)).sort()) {
        const path = join(root, who, f);
        if (path !== FIRST && f.endsWith('.jsonl')) files.push(path);
      }
    }
  }
  return files;
}

/** The question, and what a right answer must contain. */
function makeQuestion(first: readonly Obj[]) {
  // 1. The first thing the person asked, in their words.
  let request = '';
  for (const m of first) {
    if (m.role !== 'user') continue;
    const text = defaultHumanText(blocksOf(m).filter((b) => b.type === 'text').map((b) => String(b.text ?? '')).join('\n')).trim();
    if (text.split(/\s+/).length >= 4) {
      request = text;
      break;
    }
  }
  // 2. A line of the first file read, by its line number.
  let path = '';
  let lineNo = 0;
  let line = '';
  const callIds = new Map<string, string>();
  outer: for (const m of first) {
    for (const b of blocksOf(m)) {
      if (b.type === 'tool_use' && b.name === 'Read') callIds.set(String(b.id), String((b.input as Obj).file_path));
      if (b.type === 'tool_result' && callIds.has(String(b.tool_use_id))) {
        for (const raw of resultText(b).split('\n')) {
          const hit = /^\s*(\d+)[\t→](.*)$/.exec(raw);
          if (hit === null) continue;
          const text = hit[2]!.trim();
          if (Number(hit[1]) >= 12 && text.length >= 25 && /\d|=/.test(text) && !/^(#|\/\/)/.test(text)) {
            path = callIds.get(String(b.tool_use_id))!;
            lineNo = Number(hit[1]);
            line = text;
            break outer;
          }
        }
      }
    }
  }
  const words = request.split(/\s+/).slice(0, 8);
  return {
    text:
      'Two questions about the very start of this conversation. ' +
      '1) What was the first thing I asked you to do? Quote my words. ' +
      `2) Early on you read ${path}. What exactly does line ${lineNo} of that file say? Copy it character for character.`,
    request: words.join(' '),
    path,
    lineNo,
    line,
  };
}

const norm = (s: string): string => s.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
function grade(answer: string, q: ReturnType<typeof makeQuestion>) {
  const a = ` ${norm(answer)} `;
  const words = norm(q.request).split(' ');
  let request = false;
  for (let i = 0; i + 4 <= words.length; i++) if (a.includes(` ${words.slice(i, i + 4).join(' ')} `)) request = true;
  const exact = answer.replace(/\s+/g, ' ').includes(q.line.replace(/\s+/g, ' '));
  return { request, line: exact };
}

// ---------------------------------------------------------------- the runs

interface Call {
  provider: string;
  adapter: string;
  step: number;
  status: number;
  messages: number;
  sentChars: number;
  digest: boolean;
  brief: boolean;
  promptTokens?: number;
  cachedTokens?: number;
  completionTokens?: number;
  toolCalls: string[];
  /** Tools offered in the request. */
  offered: string[];
  usd: number;
  error?: string;
}
const calls: Call[] = [];
let spent = 0;

function logged(p: Provider, adapter: string): typeof fetch {
  return async (input, init) => {
    const body = typeof init?.body === 'string' ? init.body : '';
    let sent: Obj = {};
    try {
      sent = JSON.parse(body) as Obj;
    } catch {
      /* not JSON */
    }
    const messages = Array.isArray(sent.messages) ? (sent.messages as Obj[]) : [];
    const text = JSON.stringify(messages);
    const res = await fetch(input, init);
    const reply = (await res.clone().json().catch(() => undefined)) as Obj | undefined;
    const usage = (reply?.usage ?? {}) as Obj;
    const promptTokens = typeof usage.prompt_tokens === 'number' ? usage.prompt_tokens : undefined;
    const details = (usage.prompt_tokens_details ?? {}) as Obj;
    const cached = (usage.prompt_cache_hit_tokens ?? details.cached_tokens) as number | undefined;
    const completion = typeof usage.completion_tokens === 'number' ? usage.completion_tokens : undefined;
    let usd = 0;
    if (promptTokens !== undefined) {
      const [miss, hit, out] = p.price(promptTokens);
      usd = ((promptTokens - (cached ?? 0)) * miss + (cached ?? 0) * hit + (completion ?? 0) * out) / 1e6;
    }
    spent += usd;
    const choice = ((reply?.choices as Obj[] | undefined) ?? [])[0];
    const toolCalls = (((choice?.message as Obj | undefined)?.tool_calls as Obj[] | undefined) ?? []).map((c) =>
      `${(c.function as Obj).name}(${String((c.function as Obj).arguments).slice(0, 80)})`,
    );
    calls.push({
      provider: p.name,
      adapter,
      step: calls.filter((c) => c.provider === p.name && c.adapter === adapter).length + 1,
      status: res.status,
      messages: messages.length,
      sentChars: text.length,
      digest: text.includes('<foldback v='),
      brief: text.includes('<foldback-brief>'),
      promptTokens,
      cachedTokens: cached,
      completionTokens: completion,
      toolCalls,
      offered: ((sent.tools as Obj[] | undefined) ?? []).map((t) => String(((t.function ?? t) as Obj).name)),
      usd,
      error: res.ok ? undefined : JSON.stringify(reply ?? {}).slice(0, 400),
    });
    return res;
  };
}

const textOf = (c: unknown): string =>
  typeof c === 'string' ? c : Array.isArray(c) ? (c as Obj[]).map((p) => (typeof p.text === 'string' ? p.text : '')).join('') : '';

async function viaAiSdk(p: Provider, chat: Obj[], question: string): Promise<string> {
  const { generateText, jsonSchema, stepCountIs, tool } = await import('ai');
  const { createOpenAICompatible } = await import('@ai-sdk/openai-compatible');
  const provider = createOpenAICompatible({ name: p.name, baseURL: p.base, apiKey: p.key, fetch: logged(p, 'ai-sdk'), includeUsage: true });
  const fb = aiSdkFoldback({ window: WINDOW });
  const messages = [...toAiSdk(chat), { role: 'user', content: question }];
  const r = await generateText({
    model: provider.chatModel(p.model),
    instructions: SYSTEM,
    messages: messages as never,
    tools: {
      ...Object.fromEntries(
        toolNames(chat).map((n) => [n, tool({ description: `The ${n} tool.`, inputSchema: jsonSchema(ANY_INPUT as never), execute: async () => UNAVAILABLE })]),
      ),
      recall: fb.recall,
    },
    prepareStep: fb.prepareStep as never,
    stopWhen: stepCountIs(8),
    maxRetries: 1,
  } as never);
  return (r as { text: string }).text;
}

async function viaLangChain(p: Provider, chat: Obj[], question: string): Promise<string> {
  const { ChatOpenAI } = await import('@langchain/openai');
  const { AIMessage, HumanMessage, ToolMessage, createAgent, tool } = await import('langchain');
  const history = chat.map((m) => {
    if (m.role === 'user') return new HumanMessage(String(m.content));
    if (m.role === 'tool') return new ToolMessage({ content: String(m.content), tool_call_id: String(m.tool_call_id) });
    const toolCalls = ((m.tool_calls as Obj[] | undefined) ?? []).map((c) => {
      const f = c.function as Obj;
      return { id: String(c.id), name: String(f.name), args: JSON.parse(String(f.arguments)) as Obj, type: 'tool_call' as const };
    });
    return new AIMessage({ content: typeof m.content === 'string' ? m.content : '', tool_calls: toolCalls });
  });
  const model = new ChatOpenAI({ model: p.model, apiKey: p.key, maxRetries: 1, configuration: { baseURL: p.base, fetch: logged(p, 'langchain') } });
  const stubs = toolNames(chat).map((n) => tool(async () => UNAVAILABLE, { name: n, description: `The ${n} tool.`, schema: ANY_INPUT as never }));
  const agent = createAgent({ model, tools: stubs, systemPrompt: SYSTEM, middleware: [langchainFoldback({ window: WINDOW })] });
  // 25 is LangChain's own default
  const out = (await agent.invoke({ messages: [...history, new HumanMessage(question)] }, { recursionLimit: 25 })) as { messages: { content: unknown }[] };
  return textOf(out.messages[out.messages.length - 1]!.content);
}

async function viaAgents(p: Provider, chat: Obj[], question: string): Promise<string> {
  const sdk = await import('@openai/agents');
  const { default: OpenAI } = await import('openai');
  sdk.setTracingDisabled(true); // nothing goes to OpenAI's trace store
  const client = new OpenAI({ apiKey: p.key, baseURL: p.base, maxRetries: 1, fetch: logged(p, 'openai-agents') as never });
  const model = new sdk.OpenAIChatCompletionsModel(client as never, p.model);
  const fb = agentsFoldback({ window: WINDOW });
  const stubs = toolNames(chat).map((n) =>
    sdk.tool({ name: n, description: `The ${n} tool.`, parameters: { ...ANY_INPUT, required: [] } as never, strict: false, execute: async () => UNAVAILABLE }),
  );
  const agent = new sdk.Agent({ name: 'coder', instructions: SYSTEM, model, tools: [...stubs, fb.recall] });
  const r = await fb.run(agent, [...toAgents(chat), { role: 'user', content: question }] as never, { maxTurns: 8 });
  return String(r.finalOutput ?? '');
}

const ADAPTERS: Record<string, typeof viaAiSdk> = { 'ai-sdk': viaAiSdk, langchain: viaLangChain, 'openai-agents': viaAgents };

async function main(): Promise<void> {
  const maxUsd = Number(arg('max-usd', '12'));
  const wantProviders = arg('providers', 'deepseek,grok').split(',');
  const wantAdapters = arg('adapters', Object.keys(ADAPTERS).join(',')).split(',');
  const files = sessions();
  const parsed = files.map((f) => parseClaudeCode(readFileSync(f, 'utf8')) as unknown as Obj[]);
  const q = makeQuestion(parsed[0]!);
  if (q.path === '' || q.request === '') throw new Error('no question could be made from the first session');
  const chat = parsed.flatMap((h) => toChat(h));
  const chars = JSON.stringify(chat).length;
  console.log(`${files.length} public sessions, ${chat.length} messages, ${(chars / 1e6).toFixed(1)}M characters; window ${WINDOW.toLocaleString()} tokens`);
  console.log(`question: ${q.text}\n  must contain: "${q.request}..." and line ${q.lineNo}: ${q.line}\n`);

  const results: Obj[] = [];
  for (const p of PROVIDERS.filter((x) => wantProviders.includes(x.name))) {
    for (const name of wantAdapters) {
      if (spent >= maxUsd) {
        console.log(`stopping: $${spent.toFixed(2)} spent, cap $${maxUsd}`);
        break;
      }
      const t0 = Date.now();
      let answer = '';
      let error: string | undefined;
      try {
        answer = await ADAPTERS[name]!(p, chat, q.text);
      } catch (e) {
        error = e instanceof Error ? e.message.slice(0, 400) : String(e).slice(0, 400);
      }
      const mine = calls.filter((c) => c.provider === p.name && c.adapter === name);
      const g = grade(answer, q);
      results.push({ provider: p.name, model: p.model, adapter: name, seconds: (Date.now() - t0) / 1000, answer, grade: g, error, calls: mine });
      console.log(`== ${p.name} ${p.model} via ${name}: ${(Date.now() - t0) / 1000}s${error ? `  ERROR ${error}` : ''}`);
      for (const c of mine) {
        const cache = c.promptTokens && c.cachedTokens !== undefined ? ` (${Math.round((100 * c.cachedTokens) / c.promptTokens)}% from cache)` : '';
        console.log(
          `  step ${c.step}: HTTP ${c.status}, ${c.messages} messages, ${c.promptTokens?.toLocaleString() ?? '?'} prompt tokens${cache}` +
            `, ${(c.sentChars / (c.promptTokens ?? NaN)).toFixed(2)} chars/token, digest ${c.digest ? 'yes' : 'NO'}, brief ${c.brief ? 'yes' : 'no'}` +
            `, tools offered: ${c.offered.join(', ') || 'NONE'}${c.toolCalls.length ? `, called ${c.toolCalls.join(', ')}` : ''}, $${c.usd.toFixed(3)}${c.error ? `\n    ${c.error}` : ''}`,
        );
      }
      console.log(`  answer: ${answer.replace(/\s+/g, ' ').slice(0, 600)}`);
      console.log(`  first request quoted: ${g.request ? 'yes' : 'NO'}; line ${q.lineNo} exact: ${g.line ? 'yes' : 'NO'}\n`);
    }
  }
  console.log(`spent about $${spent.toFixed(2)}`);
  mkdirSync('bench/results', { recursive: true });
  writeFileSync('bench/results/live-adapters.json', JSON.stringify({ window: WINDOW, question: q, spentUsd: spent, results }, null, 2));
}

// Only when run: importing this file must never start paid model calls.
if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().catch((e) => {
    console.error(e);
    process.exit(1);
  });
}
