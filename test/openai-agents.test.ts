import assert from 'node:assert/strict';
import { test } from 'node:test';
import { openaiChat } from './helpers.js';
import { toAgents } from './convert.js';

type Obj = Record<string, unknown>;
const skip = Number(process.versions.node.split('.')[0]) < 22 ? 'run on Node 22' : false;

const textOf = (m: Obj): string => {
  const c = m.content;
  if (typeof c === 'string') return c;
  return Array.isArray(c) ? (c as Obj[]).map((p) => (typeof p.text === 'string' ? p.text : '')).join('') : '';
};
// The SDK saves items to a session without their ids, so the next turn sends them without; compare the rest.
const plain = (m: unknown): string => JSON.stringify(m, (k, v: unknown) => (k === 'id' ? undefined : v));
const keeps = (a: readonly unknown[], b: readonly unknown[]): boolean => a.length <= b.length && a.every((m, i) => plain(m) === plain(b[i]));
const call = (callId: string, name: string, args: Obj): Obj[] => [
  { type: 'function_call', id: `fc_${callId}`, callId, name, arguments: JSON.stringify(args), status: 'completed' },
];
const say = (text: string): Obj[] => [
  { type: 'message', id: `msg_${text.length}`, role: 'assistant', status: 'completed', content: [{ type: 'output_text', text }] },
];

async function setup() {
  const sdk = await import('@openai/agents');
  const { foldback } = await import('../src/openai-agents.js');
  sdk.setTracingDisabled(true);

  /** A model that answers from a script and keeps what it was sent. */
  class Scripted {
    seen: Obj[][] = [];
    constructor(private replies: Obj[][]) {}
    async getResponse(request: { input: unknown }) {
      this.seen.push(structuredClone(request.input) as Obj[]);
      return { usage: new sdk.Usage(), output: this.replies.shift() as never, responseId: `resp_${this.seen.length}` };
    }
    async *getStreamedResponse(request: { input: unknown }): AsyncIterable<unknown> {
      this.seen.push(structuredClone(request.input) as Obj[]);
      const output = this.replies.shift();
      yield { type: 'response_started' };
      const usage = { requests: 1, inputTokens: 0, outputTokens: 0, totalTokens: 0 };
      yield { type: 'response_done', response: { id: `resp_${this.seen.length}`, usage, output } };
    }
  }
  const runShell = sdk.tool({
    name: 'run_shell',
    description: 'Run a shell command.',
    parameters: { type: 'object', properties: { command: { type: 'string' } }, required: [], additionalProperties: true },
    strict: false,
    execute: async () => 'PASS src/mod_3.test.ts',
  });
  return { sdk, foldback, Scripted, runShell };
}

test('Agents SDK: fb.run sends the folded items, the session keeps the real ones, and recall works', { skip }, async () => {
  const { sdk, foldback, Scripted, runShell } = await setup();
  const window = 60_000;
  const fb = foldback({ window });
  const model = new Scripted([
    call('c1', 'run_shell', { command: 'npm test -- mod_3' }),
    call('c2', 'recall', { query: 'handler_3 reject empty input' }),
    say('handler_3 now rejects empty input.'),
    say('Looking at handler_6 next.'),
  ]);
  const agent = new sdk.Agent({ name: 'coder', instructions: 'You are a coding agent.', model: model as never, tools: [runShell, fb.recall] });
  const session = new sdk.MemorySession();
  const old = toAgents(openaiChat(80));
  await session.addItems(old as never);

  const question = 'Why did the handler_3 tests fail before, and is it fixed?';
  await fb.run(agent, question, { session });
  assert.equal(model.seen.length, 3);
  for (const sent of model.seen) {
    const tokens = Math.ceil(JSON.stringify(sent).length / 4);
    assert.ok(tokens < window * 0.85, `${tokens} tokens sent`);
    assert.ok(sent.some((m) => m.role === 'user' && textOf(m).startsWith('<foldback v="1"')), 'a digest');
  }
  const first = model.seen[0]!;
  const ask = first.findIndex((m) => m.role === 'user' && textOf(m) === question);
  assert.ok(ask > 0, 'the request is sent as it is');
  assert.match(textOf(first[ask - 1]!), /^<foldback-brief>[\s\S]*handler_3/);
  assert.ok(keeps(model.seen[0]!, model.seen[1]!) && keeps(model.seen[1]!, model.seen[2]!), 'each step only adds at the end');
  const recalled = model.seen[2]!.filter((m) => m.type === 'function_call_result').pop()!;
  assert.match(JSON.stringify(recalled.output), /handler_3/);

  // the session holds what was said and done, never a digest or a brief
  const saved = (await session.getItems()) as Obj[];
  assert.ok(!JSON.stringify(saved).includes('<foldback'), 'no digest or brief saved');
  assert.equal(saved.length, old.length + 6);
  assert.equal(textOf(saved[old.length]!), question);

  // the next turn starts with what the last step of this one sent
  await fb.run(agent, 'Good. What about handler_6?', { session });
  assert.ok(keeps(model.seen[2]!, model.seen[3]!), 'the cached prefix still matches on the next turn');
  assert.ok(!JSON.stringify(await session.getItems()).includes('<foldback'));
});

test('Agents SDK: one foldback serving two conversations at once recalls from the right one', { skip }, async () => {
  const { sdk, foldback, Scripted } = await setup();
  const fb = foldback({ window: 60_000 });
  const make = (secret: string) => {
    const items = toAgents(openaiChat(80));
    items.splice(10, 0, { role: 'user', content: `Remember the codeword ${secret} for later.` });
    return items;
  };
  const conversations = ['zebra-417', 'walrus-902'].map((secret) => ({
    secret,
    model: new Scripted([call('r', 'recall', { query: 'codeword' }), say('ok')]),
    items: make(secret),
  }));
  await Promise.all(
    conversations.map(async (c) => {
      const agent = new sdk.Agent({ name: 'a', instructions: 'x', model: c.model as never, tools: [fb.recall] });
      await fb.run(agent, [...c.items, { role: 'user', content: 'What was the codeword?' }] as never);
    }),
  );
  for (const c of conversations) {
    const answer = JSON.stringify(c.model.seen[1]!.filter((m) => m.type === 'function_call_result').pop()!.output);
    const other = conversations.find((o) => o !== c)!.secret;
    assert.ok(answer.includes(c.secret), `found ${c.secret}`);
    assert.ok(!answer.includes(other), `never ${other}`);
  }
});

test('Agents SDK: recall outside fb.run says so instead of guessing a conversation', { skip }, async () => {
  const { sdk, foldback, Scripted } = await setup();
  const fb = foldback({ window: 60_000 });
  const model = new Scripted([call('r', 'recall', { query: 'handler_3' }), say('ok')]);
  const agent = new sdk.Agent({ name: 'a', instructions: 'x', model: model as never, tools: [fb.recall] });
  const items = [...toAgents(openaiChat(80)), { role: 'user', content: 'What about handler_3?' }];
  await sdk.run(agent, items as never, { callModelInputFilter: fb.filter });
  assert.ok(model.seen[0]!.some((m) => textOf(m).startsWith('<foldback v="1"')), 'the filter alone still folds');
  assert.match(JSON.stringify(model.seen[1]!.filter((m) => m.type === 'function_call_result').pop()), /only works in a run started with fb\.run/);
});

test('Agents SDK: a whole chat passed in one turn with a session is saved whole, never folded', { skip }, async () => {
  const { sdk, foldback, Scripted } = await setup();
  const fb = foldback({ window: 60_000 });
  const model = new Scripted([say('ok')]);
  const agent = new sdk.Agent({ name: 'a', instructions: 'x', model: model as never, tools: [fb.recall] });
  const session = new sdk.MemorySession();
  const items = [...toAgents(openaiChat(80)), { role: 'user', content: 'What next?' }];
  await fb.run(agent, items as never, { session });
  assert.ok(model.seen[0]!.some((m) => textOf(m).startsWith('<foldback v="1"')), 'the model got the folded chat');
  const saved = (await session.getItems()) as Obj[];
  assert.ok(!JSON.stringify(saved).includes('<foldback'), 'no digest or brief saved');
  assert.equal(saved.length, items.length + 1);
  assert.ok(items.every((m, i) => plain(m) === plain(saved[i])), 'every item saved as it was');
});

test('Agents SDK: a streamed run folds the same way and recall works', { skip }, async () => {
  const { sdk, foldback, Scripted } = await setup();
  const fb = foldback({ window: 60_000 });
  const model = new Scripted([call('r', 'recall', { query: 'handler_3 reject empty input' }), say('Fixed.')]);
  const agent = new sdk.Agent({ name: 'a', instructions: 'x', model: model as never, tools: [fb.recall] });
  const session = new sdk.MemorySession();
  await session.addItems(toAgents(openaiChat(80)) as never);
  const result = await fb.run(agent, 'Is handler_3 fixed?', { session, stream: true });
  for await (const event of result) void event;
  await result.completed;
  assert.equal(result.finalOutput, 'Fixed.');
  assert.equal(model.seen.length, 2);
  assert.ok(model.seen.every((sent) => sent.some((m) => textOf(m).startsWith('<foldback v="1"'))), 'a digest each step');
  assert.match(JSON.stringify(model.seen[1]!.filter((m) => m.type === 'function_call_result').pop()), /handler_3/);
  assert.ok(!JSON.stringify(await session.getItems()).includes('<foldback'), 'no digest or brief saved');
});
