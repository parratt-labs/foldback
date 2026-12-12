import assert from 'node:assert/strict';
import { test } from 'node:test';
import { compact, detectFormat, fold, loadArchive, recall, recallTool, saveArchive } from '../src/index.js';
import { anthropicChat, openaiChat } from './helpers.js';
import { toAgents, toAiSdk, toResponses, unpaired } from './convert.js';

type Obj = Record<string, unknown>;
const isObj = (v: unknown): v is Obj => typeof v === 'object' && v !== null && !Array.isArray(v);
const MARK = '<foldback v="1"';
const firstText = (m: unknown): string => {
  if (!isObj(m)) return '';
  if (typeof m.content === 'string') return m.content;
  if (Array.isArray(m.content) && isObj(m.content[0]) && typeof m.content[0].text === 'string') return m.content[0].text;
  return '';
};
const digestAt = (ms: readonly unknown[]): number => ms.findIndex((m) => isObj(m) && m.role === 'user' && firstText(m).startsWith(MARK));
const json = (ms: readonly unknown[]): string[] => ms.map((m) => JSON.stringify(m));

test('the four shapes are told apart', () => {
  assert.equal(detectFormat(anthropicChat(2)), 'anthropic');
  assert.equal(detectFormat(openaiChat(2)), 'openai');
  assert.equal(detectFormat(toResponses(openaiChat(2))), 'responses');
  assert.equal(detectFormat(toAgents(openaiChat(2))), 'responses');
  assert.equal(detectFormat(toAiSdk(openaiChat(2))), 'ai-sdk');
  // an Anthropic response object says type: 'message' too
  assert.equal(detectFormat([{ type: 'message', role: 'assistant', content: [{ type: 'tool_use', id: 't', name: 'x', input: {} }] }]), 'anthropic');
});

for (const [name, make] of [
  ['Responses API', (t: number) => toResponses(openaiChat(t))],
  ['Agents SDK', (t: number) => toAgents(openaiChat(t))],
  ['AI SDK', (t: number) => toAiSdk(openaiChat(t))],
] as const) {
  test(`${name}: the digest comes after the system part, and every kept tool result keeps its call`, () => {
    const history = make(60);
    const r = compact(history, { budget: 6000 });
    assert.equal(r.stats.compacted, true);
    const d = digestAt(r.messages);
    assert.ok(d >= 0, 'a digest');
    assert.deepEqual(unpaired(r.messages), []);
    assert.ok(r.digest.includes('mod_57.ts'), 'the digest names recent files');
    // the first kept item is never one whose reasoning item was cut
    const tail = r.stats.tailMessages;
    const first = history.length - tail;
    assert.notEqual((history[first - 1] as Obj).type, 'reasoning');
    assert.ok(r.stats.outputTokens <= 6000 * 1.1, `${r.stats.outputTokens} tokens`);
    assert.match(recall(r.archive, { query: 'handler_3 validate' }), /handler_3/);
  });
}

test('an oversized Responses tool output and an AI SDK JSON output are clipped in the kept part', () => {
  const big = 'x'.repeat(30_000);
  const items = [
    ...toResponses(openaiChat(30)),
    { role: 'user', content: [{ type: 'input_text', text: 'Read the big file.' }] },
    { type: 'function_call', call_id: 'big', name: 'read_file', arguments: '{"path":"/big.txt"}' },
    { type: 'function_call_output', call_id: 'big', output: big },
  ];
  const r = compact(items, { budget: 6000 });
  const out = r.messages[r.messages.length - 1] as Obj;
  assert.ok(typeof out.output === 'string' && out.output.length < 5000, 'clipped');
  assert.match(String(out.output), /m\d+\.0/);

  const ai = [
    ...toAiSdk(openaiChat(30)),
    { role: 'user', content: 'Fetch the rows.' },
    { role: 'assistant', content: [{ type: 'tool-call', toolCallId: 'q', toolName: 'query', input: { sql: 'select *' } }] },
    { role: 'tool', content: [{ type: 'tool-result', toolCallId: 'q', toolName: 'query', output: { type: 'json', value: { rows: big } } }] },
  ];
  const r2 = compact(ai, { budget: 6000 });
  const part = ((r2.messages[r2.messages.length - 1] as Obj).content as Obj[])[0]!;
  const output = part.output as Obj;
  assert.equal(output.type, 'text');
  assert.ok(String(output.value).length < 5000);
});

test('the recall tool comes in every shape', () => {
  assert.equal((recallTool('responses') as Obj).type, 'function');
  assert.equal((recallTool('responses') as Obj).name, 'recall');
  assert.ok(isObj((recallTool('ai-sdk') as Obj).parameters));
});

test('fold leaves a chat under the trigger as it is', () => {
  const h = openaiChat(3);
  const r = fold(h, { window: 200_000 });
  assert.equal(r.compacted, false);
  assert.deepEqual(r.messages, h);
  assert.deepEqual(r.sources, h.map((_, i) => i));
});

/** An agent loop: the model is called after every message from the person and every tool result. */
function* calls(history: readonly unknown[]): Generator<unknown[]> {
  for (let i = 1; i <= history.length; i++) {
    const last = history[i - 1] as Obj;
    if (last.role === 'user' || last.role === 'tool' || last.type === 'function_call_output') yield history.slice(0, i);
  }
}

test('fold keeps what was sent before, so the prompt cache matches between folds', () => {
  const full = openaiChat(120);
  const options = { window: 40_000 };
  let prev: string[] | undefined;
  let steps = 0;
  let kept = 0;
  const folds = new Set<string>();
  let compactBreaks = 0;
  let prevCompact: string[] | undefined;
  for (const h of calls(full)) {
    const r = fold(h, options);
    const now = json(r.messages);
    steps++;
    if (r.compacted) folds.add(firstText(r.messages[digestAt(r.messages)]));
    if (prev !== undefined && prev.length <= now.length && prev.every((m, i) => m === now[i])) kept++;
    prev = now;
    assert.ok(r.tokens <= 40_000 * 0.85, `step ${steps}: ${r.tokens} tokens`);
    // compact() on its own, for comparison: over budget it cuts somewhere new every time
    const c = json(compact(h, { budget: 16_000 }).messages);
    if (prevCompact !== undefined && !(prevCompact.length <= c.length && prevCompact.every((m, i) => m === c[i]))) compactBreaks++;
    prevCompact = c;
  }
  const breaks = steps - 1 - kept;
  assert.ok(folds.size >= 3, `${folds.size} folds`);
  assert.equal(breaks, folds.size, 'the sent messages only change where a new fold is made');
  assert.ok(compactBreaks > breaks * 5, `compact alone changes ${compactBreaks} times, fold ${breaks}`);
});

test('fold gives the same messages in a fresh process', () => {
  const h = toResponses(openaiChat(90));
  const a = fold(h, { window: 30_000, briefPlacement: 'before' });
  const b = fold(structuredClone(h), { window: 30_000, briefPlacement: 'before' });
  assert.equal(a.compacted, true);
  assert.deepEqual(json(a.messages), json(b.messages));
});

test('after a fold the newest request carries a brief, and earlier ones keep theirs', () => {
  const base = openaiChat(80);
  const ask = (text: string): Obj => ({ role: 'user', content: text });
  const h1 = [...base, ask('What did the failing test for handler_3 say, and how was ValidationError_3 added?')];
  const r1 = fold(h1, { window: 30_000 });
  assert.equal(r1.compacted, true);
  const last1 = r1.messages[r1.messages.length - 1] as Obj;
  assert.match(String(last1.content), /^<foldback-brief>/);
  assert.match(String(last1.content), /handler_3/);
  const h2 = [...h1, { role: 'assistant', content: 'It expected handler_3 to reject empty input.' }, ask('Thanks. Now check handler_6.')];
  const r2 = fold(h2, { window: 30_000 });
  const at = r2.sources.indexOf(h1.length - 1);
  assert.equal(JSON.stringify(r2.messages[at]), JSON.stringify(last1), 'the earlier request keeps its brief');
  // the person's own messages are never changed in the history
  assert.equal((h2[h1.length - 1] as Obj).content, 'What did the failing test for handler_3 say, and how was ValidationError_3 added?');
});

test('a brief of its own goes just before the request, which is sent as it is', () => {
  const h = [...toAgents(openaiChat(80)), { role: 'user', content: 'What did the failing test for handler_3 say?' }];
  const r = fold(h, { window: 30_000, briefPlacement: 'before' });
  const last = r.messages.length - 1;
  assert.equal(r.messages[last], h[h.length - 1], 'the request object itself');
  assert.match(firstText(r.messages[last - 1]), /^<foldback-brief>/);
  assert.equal(r.sources[last - 1], -1);
});

test('at a real window, a long session stays inside it and folds rarely', () => {
  const full = anthropicChat(700);
  // CPU time, not wall time: test files run side by side and share the machine.
  const t0 = process.cpuUsage();
  let worst = 0;
  const folds = new Set<string>();
  let n = 0;
  for (let i = 200; i <= full.length; i += 37) {
    const h = full.slice(0, i);
    const r = fold(h, { window: 200_000 });
    worst = Math.max(worst, r.tokens);
    if (r.compacted) folds.add(firstText(r.messages[digestAt(r.messages)]).slice(0, 80));
    n++;
  }
  const cpu = process.cpuUsage(t0);
  const ms = Math.round((cpu.user + cpu.system) / 1000);
  // every fold makes room for trigger - budget = 60k tokens of new messages
  const total = fold(full, { window: 10_000_000 }).tokens;
  const expected = Math.ceil((total - 140_000) / 60_000) + 1;
  assert.ok(total > 3 * 200_000, `the session is ${total} tokens`);
  assert.ok(worst <= 200_000 * 0.85, `worst ${worst}`);
  assert.ok(folds.size <= expected + 1, `${folds.size} folds, ${expected} expected`);
  assert.ok(ms < 20_000, `${ms} ms of CPU for ${n} calls`);
});

test('a saved archive comes back the same, bytes included', () => {
  const bytes = new Uint8Array([0, 1, 2, 250, 255]);
  const archive = {
    v: 1 as const,
    format: 'ai-sdk' as const,
    messages: [
      { role: 'user', content: [{ type: 'text', text: 'see the image' }, { type: 'image', image: bytes, mediaType: 'image/png' }] },
      { role: 'user', content: [{ type: 'file', data: bytes.buffer.slice(0), mediaType: 'application/pdf' }] },
    ],
  };
  const back = loadArchive(saveArchive(archive));
  const img = ((back.messages[0] as Obj).content as Obj[])[1]!;
  assert.ok(img.image instanceof Uint8Array);
  assert.deepEqual([...(img.image as Uint8Array)], [...bytes]);
  const file = ((back.messages[1] as Obj).content as Obj[])[0]!;
  assert.ok(file.data instanceof ArrayBuffer);
  assert.equal(back.format, 'ai-sdk');
  assert.throws(() => loadArchive('{"v":2}'));
});

test('fold counts three characters a token by default, so code-heavy chats stay inside the real window', () => {
  const text = 'x'.repeat(30_000);
  const history = [{ role: 'user', content: text }];
  const r = fold(history, { window: 1_000_000 });
  assert.ok(r.tokens >= 10_000 && r.tokens < 10_100, `${r.tokens} tokens for 30,000 characters`);
  const mine = fold(history, { window: 1_000_000, countTokens: (t) => Math.ceil(t.length / 4) });
  assert.ok(mine.tokens >= 7_500 && mine.tokens < 7_600, `${mine.tokens} tokens with a counter of your own`);
});
