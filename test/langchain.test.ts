import assert from 'node:assert/strict';
import { test } from 'node:test';
import { openaiChat } from './helpers.js';

type Obj = Record<string, unknown>;
const skip = Number(process.versions.node.split('.')[0]) < 20 ? 'langchain 1.x needs Node 20' : false;

interface Call {
  id: string;
  function: { name: string; arguments: string };
}

const textOf = (m: Obj): string => {
  const c = m.content;
  if (typeof c === 'string') return c;
  return Array.isArray(c) ? (c as Obj[]).map((p) => (typeof p.text === 'string' ? p.text : '')).join('') : '';
};
const shape = (ms: readonly Obj[]): string[] => ms.map((m) => `${String(m.type)}|${textOf(m)}|${JSON.stringify(m.tool_calls ?? null)}`);

test('LangChain: the middleware sends the folded chat, keeps the agent state whole, and recall reads it', { skip }, async () => {
  const { AIMessage, HumanMessage, ToolMessage, createAgent, createMiddleware, tool } = await import('langchain');
  const { BaseChatModel } = await import('@langchain/core/language_models/chat_models');
  const { foldback } = await import('../src/langchain.js');

  /** A chat model that answers from a script and keeps what it was sent. */
  class Scripted extends BaseChatModel {
    seen: Obj[][] = [];
    constructor(private replies: InstanceType<typeof AIMessage>[]) {
      super({});
    }
    _llmType(): string {
      return 'scripted';
    }
    bindTools(): this {
      return this;
    }
    async _generate(messages: unknown[]) {
      this.seen.push(messages as Obj[]);
      const message = this.replies.shift()!;
      return { generations: [{ text: '', message }] };
    }
  }

  const window = 60_000;
  const history = openaiChat(80)
    .filter((m) => m.role !== 'system')
    .map((m) => {
      if (m.role === 'user') return new HumanMessage(String(m.content));
      if (m.role === 'tool') return new ToolMessage({ content: String(m.content), tool_call_id: String(m.tool_call_id) });
      return new AIMessage({
        content: typeof m.content === 'string' ? m.content : '',
        tool_calls: ((m.tool_calls ?? []) as Call[]).map((c) => ({ id: c.id, name: c.function.name, args: JSON.parse(c.function.arguments), type: 'tool_call' as const })),
      });
    });
  history.push(new HumanMessage('Why did the handler_3 tests fail before, and is it fixed?'));

  const model = new Scripted([
    new AIMessage({ content: '', tool_calls: [{ id: 'c1', name: 'run_shell', args: { command: 'npm test -- mod_3' }, type: 'tool_call' }] }),
    new AIMessage({ content: '', tool_calls: [{ id: 'c2', name: 'recall', args: { query: 'handler_3 reject empty input' }, type: 'tool_call' }] }),
    new AIMessage('handler_3 now rejects empty input.'),
  ]);
  const runShell = tool(async () => 'PASS src/mod_3.test.ts', {
    name: 'run_shell',
    description: 'Run a shell command.',
    schema: { type: 'object', properties: { command: { type: 'string' } } },
  });
  const agent = createAgent({
    model,
    tools: [runShell],
    systemPrompt: 'You are a coding agent.',
    middleware: [foldback({ window }), createMiddleware({ name: 'after', wrapModelCall: (request, handler) => handler(request) })],
  });
  const state = await agent.invoke({ messages: history });

  assert.equal(model.seen.length, 3);
  for (const sent of model.seen) {
    const tokens = Math.ceil(JSON.stringify(sent.map(textOf)).length / 4);
    assert.ok(tokens < window * 0.85, `${tokens} tokens sent`);
    assert.ok(sent.some((m) => m.type === 'human' && textOf(m).startsWith('<foldback v="1"')), 'a digest');
  }
  const ask = model.seen[0]!.filter((m) => m.type === 'human').pop()!;
  assert.match(textOf(ask), /^<foldback-brief>[\s\S]*handler_3[\s\S]*Why did the handler_3 tests fail before/);
  const [a, b, c] = model.seen.map(shape);
  assert.ok(a!.every((m, i) => m === b![i]) && b!.every((m, i) => m === c![i]), 'each step only adds at the end');

  const recalled = model.seen[2]!.filter((m) => m.type === 'tool').pop()!;
  assert.match(textOf(recalled), /handler_3/);

  // the agent state keeps every message as it was, and no digest or brief
  const messages = (state as unknown as { messages: Obj[] }).messages;
  assert.equal(messages.length, history.length + 5);
  assert.ok(!messages.some((m) => textOf(m).includes('<foldback')));
  assert.equal(textOf(messages[history.length - 1]!), 'Why did the handler_3 tests fail before, and is it fixed?');
});
