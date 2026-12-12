import assert from 'node:assert/strict';
import { test } from 'node:test';
import { openaiChat } from './helpers.js';
import { toAiSdk } from './convert.js';

type Obj = Record<string, unknown>;
const skip = Number(process.versions.node.split('.')[0]) < 22 ? 'AI SDK 7 needs Node 22' : false;
const text = (m: Obj): string => {
  const c = m.content;
  if (typeof c === 'string') return c;
  return Array.isArray(c) ? (c as Obj[]).map((p) => (typeof p.text === 'string' ? p.text : '')).join('') : '';
};
const usage = { inputTokens: { total: 10, noCache: 10, cacheRead: 0, cacheWrite: 0 }, outputTokens: { total: 5, text: 5, reasoning: 0 } };
const call = (id: string, toolName: string, input: Obj) => ({
  content: [{ type: 'tool-call' as const, toolCallId: id, toolName, input: JSON.stringify(input) }],
  finishReason: { unified: 'tool-calls' as const, raw: undefined },
  usage,
  warnings: [],
});
const say = (t: string) => ({ content: [{ type: 'text' as const, text: t }], finishReason: { unified: 'stop' as const, raw: undefined }, usage, warnings: [] });

/** Everything sent in `a` is sent again, unchanged, at the start of `b`. */
const keeps = (a: readonly unknown[], b: readonly unknown[]): boolean =>
  a.length <= b.length && a.every((m, i) => JSON.stringify(m) === JSON.stringify(b[i]));

test('AI SDK: generateText sends the folded chat, keeps it stable across steps and turns, and recall works', { skip }, async () => {
  const { generateText, jsonSchema, stepCountIs, tool } = await import('ai');
  const { MockLanguageModelV4 } = await import('ai/test');
  const { foldback } = await import('../src/ai-sdk.js');

  const window = 60_000;
  const fb = foldback({ window });
  const prompts: Obj[][] = [];
  const replies = [
    call('c1', 'run_shell', { command: 'npm test -- mod_3' }),
    call('c2', 'recall', { query: 'handler_3 reject empty input' }),
    say('handler_3 now rejects empty input.'),
    say('Looking at handler_6 next.'),
  ];
  const model = new MockLanguageModelV4({
    doGenerate: async (options) => {
      prompts.push(structuredClone(options.prompt) as unknown as Obj[]);
      return replies.shift()!;
    },
  });
  const tools = {
    run_shell: tool({
      description: 'Run a shell command.',
      inputSchema: jsonSchema<{ command: string }>({ type: 'object', properties: { command: { type: 'string' } } }),
      execute: async () => 'PASS src/mod_3.test.ts',
    }),
    recall: fb.recall,
  };

  const history = toAiSdk(openaiChat(80)).filter((m) => m.role !== 'system');
  history.push({ role: 'user', content: 'Why did the handler_3 tests fail before, and is it fixed?' });
  const before = JSON.stringify(history);
  const r1 = await generateText({ model, instructions: 'You are a coding agent.', messages: history as never, tools, prepareStep: fb.prepareStep, stopWhen: stepCountIs(5) });
  assert.equal(prompts.length, 3);
  assert.equal(JSON.stringify(history), before, 'your messages are not changed');

  for (const p of prompts) {
    const tokens = Math.ceil(JSON.stringify(p).length / 4);
    assert.ok(tokens < window * 0.85, `${tokens} tokens sent`);
    assert.ok(p.some((m) => m.role === 'user' && text(m).startsWith('<foldback v="1"')), 'a digest');
  }
  const ask = prompts[0]!.filter((m) => m.role === 'user').pop()!;
  assert.match(text(ask), /^<foldback-brief>[\s\S]*handler_3[\s\S]*Why did the handler_3 tests fail before/);
  assert.ok(keeps(prompts[0]!, prompts[1]!) && keeps(prompts[1]!, prompts[2]!), 'each step only adds at the end');

  // the recall tool read the archive of this conversation
  const recalled = prompts[2]!.filter((m) => m.role === 'tool').pop()!;
  assert.match(JSON.stringify(recalled), /handler_3/);
  assert.doesNotMatch(JSON.stringify(recalled), /Nothing has been folded/);

  // the messages to save are only what the model and tools added
  // AI SDK 7 keeps every step's messages in responseMessages; 5 and 6 in response.messages
  const added = ((r1 as unknown as { responseMessages?: Obj[] }).responseMessages ?? r1.response.messages) as Obj[];
  assert.deepEqual(added.map((m) => m.role), ['assistant', 'tool', 'assistant', 'tool', 'assistant']);
  assert.ok(!JSON.stringify(added).includes('<foldback'));

  // the next turn: what turn one sent is still the start of what is sent
  const history2 = [...history, ...added, { role: 'user', content: 'Good. What about handler_6?' }];
  await generateText({ model, instructions: 'You are a coding agent.', messages: history2 as never, tools, prepareStep: fb.prepareStep, stopWhen: stepCountIs(5) });
  assert.equal(prompts.length, 4);
  assert.ok(keeps(prompts[2]!, prompts[3]!), 'the cached prefix still matches on the next turn');
  assert.match(text(prompts[3]!.filter((m) => m.role === 'user').pop()!), /^<foldback-brief>[\s\S]*Good\. What about handler_6\?$/);
});

test('AI SDK: a short chat is sent as it is, and recall says there is nothing to read', { skip }, async () => {
  const { generateText, stepCountIs } = await import('ai');
  const { MockLanguageModelV4 } = await import('ai/test');
  const { foldback } = await import('../src/ai-sdk.js');
  const fb = foldback({ window: 200_000 });
  const prompts: Obj[][] = [];
  const replies = [call('r1', 'recall', { query: 'anything' }), say('ok')];
  const model = new MockLanguageModelV4({
    doGenerate: async (options) => {
      prompts.push(structuredClone(options.prompt) as unknown as Obj[]);
      return replies.shift()!;
    },
  });
  const history = toAiSdk(openaiChat(2)).filter((m) => m.role !== 'system');
  await generateText({ model, messages: history as never, tools: { recall: fb.recall }, prepareStep: fb.prepareStep, stopWhen: stepCountIs(3) });
  assert.ok(!JSON.stringify(prompts[0]).includes('<foldback'));
  assert.match(JSON.stringify(prompts[1]!.filter((m) => m.role === 'tool').pop()), /Nothing has been folded/);
});

test('AI SDK: two conversations at once, sharing their first messages, each recall only their own', { skip }, async () => {
  const { generateText, stepCountIs } = await import('ai');
  const { MockLanguageModelV4 } = await import('ai/test');
  const { foldback } = await import('../src/ai-sdk.js');
  const fb = foldback({ window: 60_000 });
  // the same message objects at the start of both, past the fold point
  const shared = toAiSdk(openaiChat(80)).filter((m) => m.role !== 'system');
  const conversations = ['zebra-417', 'walrus-902'].map((secret) => {
    const prompts: Obj[][] = [];
    const replies = [call('r', 'recall', { query: 'codeword' }), say('ok')];
    const model = new MockLanguageModelV4({
      doGenerate: async (options) => {
        prompts.push(structuredClone(options.prompt) as unknown as Obj[]);
        return replies.shift()!;
      },
    });
    const messages = [
      ...shared,
      { role: 'user', content: `Remember the codeword ${secret} for later.` },
      { role: 'assistant', content: 'Noted.' },
      { role: 'user', content: 'What was the codeword?' },
    ];
    return { secret, prompts, model, messages };
  });
  await Promise.all(
    conversations.map((c) =>
      generateText({ model: c.model, messages: c.messages as never, tools: { recall: fb.recall }, prepareStep: fb.prepareStep, stopWhen: stepCountIs(3) }),
    ),
  );
  for (const c of conversations) {
    const other = conversations.find((o) => o !== c)!.secret;
    const answer = JSON.stringify(c.prompts[1]!.filter((m) => m.role === 'tool').pop());
    assert.ok(answer.includes(c.secret), `found ${c.secret}`);
    assert.ok(!answer.includes(other), `never ${other}`);
    assert.ok(!JSON.stringify(c.prompts).includes(other), `${other} never sent`);
  }
});

test('AI SDK: streamText folds the same way', { skip }, async () => {
  const { jsonSchema, simulateReadableStream, stepCountIs, streamText, tool } = await import('ai');
  const { MockLanguageModelV4 } = await import('ai/test');
  const { foldback } = await import('../src/ai-sdk.js');
  const fb = foldback({ window: 60_000 });
  const prompts: Obj[][] = [];
  const finish = (unified: 'tool-calls' | 'stop') => ({ type: 'finish' as const, finishReason: { unified, raw: undefined }, usage });
  const streams = [
    [{ type: 'stream-start' as const, warnings: [] }, { type: 'tool-call' as const, toolCallId: 's1', toolName: 'run_shell', input: '{"command":"npm test"}' }, finish('tool-calls')],
    [
      { type: 'stream-start' as const, warnings: [] },
      { type: 'text-start' as const, id: 't' },
      { type: 'text-delta' as const, id: 't', delta: 'All green.' },
      { type: 'text-end' as const, id: 't' },
      finish('stop'),
    ],
  ];
  const model = new MockLanguageModelV4({
    doStream: async (options) => {
      prompts.push(structuredClone(options.prompt) as unknown as Obj[]);
      return { stream: simulateReadableStream({ chunks: streams.shift()! as never[] }) };
    },
  });
  const history = toAiSdk(openaiChat(80)).filter((m) => m.role !== 'system');
  history.push({ role: 'user', content: 'Run the handler_3 tests again.' });
  const result = streamText({
    model,
    messages: history as never,
    tools: {
      run_shell: tool({ inputSchema: jsonSchema<{ command: string }>({ type: 'object', properties: { command: { type: 'string' } } }), execute: async () => 'PASS' }),
      recall: fb.recall,
    },
    prepareStep: fb.prepareStep,
    stopWhen: stepCountIs(3),
  });
  assert.equal(await result.text, 'All green.');
  assert.equal(prompts.length, 2);
  for (const p of prompts) assert.ok(p.some((m) => m.role === 'user' && text(m).startsWith('<foldback v="1"')), 'a digest');
  assert.match(text(prompts[0]!.filter((m) => m.role === 'user').pop()!), /^<foldback-brief>[\s\S]*Run the handler_3 tests again\.$/);
  assert.ok(keeps(prompts[0]!, prompts[1]!), 'each step only adds at the end');
});
