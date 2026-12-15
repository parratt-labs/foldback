import assert from 'node:assert/strict';
import { test } from 'node:test';
import { compact, estimateTokens, rebrief, recall, recallTool } from '../src/index.js';
import { fromClaudeCode, parseClaudeCode } from '../src/claude-code.js';
import { anthropicChat, openaiChat } from './helpers.js';

type Obj = Record<string, unknown>;
const isObj = (v: unknown): v is Obj => typeof v === 'object' && v !== null && !Array.isArray(v);
const MARK = '<foldback v="1"';

function digestIndex(messages: readonly unknown[]): number {
  return messages.findIndex((m) => isObj(m) && m.role === 'user' && typeof m.content === 'string' && m.content.startsWith(MARK));
}

/** Every tool result in the kept messages must have its tool call kept too. */
function assertPaired(messages: readonly unknown[]): void {
  const calls = new Set<string>();
  for (const m of messages) {
    if (!isObj(m)) continue;
    if (Array.isArray(m.tool_calls)) for (const tc of m.tool_calls) if (isObj(tc) && typeof tc.id === 'string') calls.add(tc.id);
    if (m.role === 'tool') {
      assert.ok(typeof m.tool_call_id === 'string' && calls.has(m.tool_call_id), `tool message without its call: ${String(m.tool_call_id)}`);
    }
    if (!Array.isArray(m.content)) continue;
    for (const b of m.content) {
      if (!isObj(b)) continue;
      if (b.type === 'tool_use' && typeof b.id === 'string') calls.add(b.id);
      if (b.type === 'tool_result') {
        assert.ok(typeof b.tool_use_id === 'string' && calls.has(b.tool_use_id), `tool result without its call: ${String(b.tool_use_id)}`);
      }
    }
  }
}

test('a conversation that already fits is returned as it is', () => {
  const chat = anthropicChat(2);
  const r = compact(chat, { budget: 100000 });
  assert.equal(r.stats.compacted, false);
  assert.deepEqual(r.messages, chat);
  assert.equal(r.digest, '');
  assert.equal(r.archive.messages.length, chat.length);
});

test('the same input always gives the same output', () => {
  const a = compact(anthropicChat(80), { budget: 4000 });
  const b = compact(anthropicChat(80), { budget: 4000 });
  assert.equal(JSON.stringify(a.messages), JSON.stringify(b.messages));
  assert.equal(a.digest, b.digest);
});

test('the input is not changed', () => {
  const chat = anthropicChat(40);
  const before = JSON.stringify(chat);
  compact(chat, { budget: 3000 });
  assert.equal(JSON.stringify(chat), before);
});

test('Anthropic format: system first, then the digest, then a valid run of recent messages', () => {
  const chat = anthropicChat(80);
  const r = compact(chat, { budget: 4000 });
  assert.equal(r.stats.compacted, true);
  assert.deepEqual(r.messages[0], chat[0]);
  assert.equal(digestIndex(r.messages), 1);
  const tail = r.messages.slice(2);
  assert.ok(tail.length > 0);
  // the kept messages are the end of the original conversation
  assert.equal(r.stats.tailMessages, tail.length);
  const first = tail[0] as Obj;
  const startsOnResult = Array.isArray(first.content) && first.content.some((b) => isObj(b) && b.type === 'tool_result');
  assert.equal(startsOnResult, false);
  assertPaired(tail);
  assert.ok(r.stats.outputTokens <= 4000, `over budget: ${r.stats.outputTokens}`);
  assert.ok(r.stats.inputTokens > 40000);
});

test('OpenAI format: tool messages keep their calls, the cut never lands on a tool message', () => {
  const chat = openaiChat(80);
  const r = compact(chat, { budget: 4000 });
  assert.equal(r.archive.format, 'openai');
  assert.equal(digestIndex(r.messages), 1);
  const tail = r.messages.slice(2);
  assert.notEqual((tail[0] as Obj).role, 'tool');
  assertPaired(tail);
  assert.ok(r.stats.outputTokens <= 4000);
  // a failed command is recognised without an error flag
  assert.match(r.digest, /## Errors/);
});

test('the output stays inside the budget across sizes', () => {
  const chat = anthropicChat(120);
  for (const budget of [1500, 3000, 6000, 12000]) {
    const r = compact(chat, { budget });
    assert.ok(r.stats.outputTokens <= budget, `budget ${budget}: got ${r.stats.outputTokens}`);
    assert.ok(r.stats.outputTokens >= budget * 0.6, `budget ${budget}: only ${r.stats.outputTokens} used`);
  }
});

test('a custom token counter is respected', () => {
  const count = (text: string): number => Math.ceil(text.length / 2);
  const r = compact(anthropicChat(80), { budget: 6000, countTokens: count });
  const text = r.messages
    .slice(1)
    .map((m) => JSON.stringify((m as Obj).content))
    .join('');
  assert.ok(r.stats.outputTokens <= 6000);
  assert.ok(count(text) <= 6000 * 1.15, 'the counted output is close to the budget');
});

test('the digest names what the conversation was about', () => {
  const r = compact(anthropicChat(80), { budget: 6000 });
  const d = r.digest;
  assert.match(d, /## Timeline/);
  assert.match(d, /\[t1\] USER: Request 1:/); // the first request is always listed
  assert.match(d, /## Files/);
  assert.match(d, /root: \/work\/app\/src\//);
  assert.match(d, /mod_7\d\.ts/); // recent files
  assert.match(d, /## Commands\nrun from: \/work\/app/);
  assert.match(d, /npm test/);
  assert.match(d, /## Web\nhttps:\/\/docs\.example\.com\/guide\/validation-\d+/); // the address keeps its scheme
  assert.match(d, /## Errors/);
  assert.match(d, /expected handler_\d+ to reject empty input/);
  assert.match(d, /ValidationError_\d+/); // code names
  assert.match(d, /> \$ npm test -- mod_\d+/); // step log of the latest turns
});

test('a request still waiting for its reply is always kept word for word', () => {
  const chat = anthropicChat(60);
  chat.push({ role: 'user', content: 'One more thing: rename handler_60 to handleSixty everywhere.' });
  const r = compact(chat, { budget: 2000 });
  assert.deepEqual(r.messages[r.messages.length - 1], chat[chat.length - 1]);
});

test('a tool call still waiting for its result is kept with what it needs', () => {
  const chat = anthropicChat(60);
  chat.push({ role: 'user', content: 'Run the whole suite.' });
  chat.push({ role: 'assistant', content: [{ type: 'tool_use', id: 'tu_last', name: 'Bash', input: { command: 'npm test' } }] });
  chat.push({ role: 'user', content: [{ type: 'tool_result', tool_use_id: 'tu_last', content: 'all green' }] });
  const r = compact(chat, { budget: 2000 });
  const tail = r.messages.slice(digestIndex(r.messages) + 1);
  assertPaired(tail);
  assert.deepEqual(tail[tail.length - 1], chat[chat.length - 1]);
  assert.ok(tail.some((m) => isObj(m) && m.content === 'Run the whole suite.'));
});

test('text a harness injected is not taken for a request', () => {
  const chat = anthropicChat(30);
  chat.splice(9, 0, { role: 'user', content: '<system-reminder>Remember to INJECTED_NOTE_XYZ.</system-reminder>' });
  const r = compact(chat, { budget: 3000 });
  assert.ok(!/USER: [^\n]*INJECTED_NOTE_XYZ/.test(r.digest));
  assert.equal(r.stats.turns <= 30, true);
});

test('recall reads back a turn, a message, a block, and searches what was cut', () => {
  const chat = anthropicChat(80);
  const r = compact(chat, { budget: 4000 });
  // a marker that sits only in an old tool result
  assert.ok(!r.digest.includes('secret-marker-10'));
  const found = recall(r.archive, { query: 'secret-marker-10' });
  assert.match(found, /secret-marker-10/);
  const ref = /\[(m\d+\.\d+)\]/.exec(found);
  assert.ok(ref !== null);
  assert.match(recall(r.archive, { ref: ref[1]! }), /secret-marker-10/);

  const turn = recall(r.archive, { ref: 't3' });
  assert.match(turn, /Request 3:/);
  assert.match(turn, /npm test -- mod_3/);

  const message = recall(r.archive, { ref: 'm1' });
  assert.match(message, /Request 1:/);

  // paging through a long block
  const long = recall(r.archive, { ref: 'm3.0', maxChars: 300 });
  assert.match(long, /ask again with offset 300/);
  assert.match(recall(r.archive, { ref: 'm3.0', maxChars: 300, offset: 300 }), /showing 300-600/);

  assert.match(recall(r.archive, { ref: 't999' }), /There is no turn t999/);
  assert.match(recall(r.archive, { ref: 'nonsense' }), /is not a ref/);
  assert.match(recall(r.archive, { query: 'zzzz-not-there' }), /Nothing in the archive matches/);
});

test('every ref printed in the digest resolves', () => {
  const r = compact(anthropicChat(80), { budget: 4000 });
  const refs = new Set<string>();
  const body = r.digest.slice(r.digest.indexOf('## Timeline')); // the header shows example refs
  for (const m of body.matchAll(/\[((?:t|m)\d+(?:\.\d+)?)\]/g)) refs.add(m[1]!);
  assert.ok(refs.size > 20);
  for (const ref of refs) {
    const out = recall(r.archive, { ref });
    assert.ok(!/^There is no|has no block|is not a ref/.test(out), `${ref}: ${out.slice(0, 80)}`);
  }
});

test('the recall tool definition comes in both formats', () => {
  const a = recallTool('anthropic');
  assert.equal(a.name, 'recall');
  assert.ok(isObj(a.input_schema));
  const o = recallTool('openai', 'look_back');
  assert.equal(o.type, 'function');
  assert.equal((o.function as Obj).name, 'look_back');
});

test('compacting again with the archive rebuilds from the originals: no summary of a summary', () => {
  const full = anthropicChat(120);
  const cutAt = full.findIndex((m, i) => i > 400 && m.role === 'user' && typeof m.content === 'string');
  const first = full.slice(0, cutAt);
  const later = full.slice(cutAt);

  const r1 = compact(first, { budget: 4000 });
  assert.equal(r1.stats.compacted, true);
  // the conversation carries on from the compacted messages
  const r2 = compact([...r1.messages, ...later], { budget: 4000, archive: r1.archive });
  assert.equal(r2.archive.messages.length, full.length);
  assert.deepEqual(r2.archive.messages, full);

  const direct = compact(full, { budget: 4000 });
  assert.equal(r2.digest, direct.digest);
  assert.equal(JSON.stringify(r2.messages), JSON.stringify(direct.messages));
  assert.equal(r2.messages.filter((m) => isObj(m) && typeof m.content === 'string' && m.content.startsWith(MARK)).length, 1);
});

test('without the archive the older digest is carried, and said to be', () => {
  const full = anthropicChat(120);
  const r1 = compact(full.slice(0, 500), { budget: 4000 });
  const r2 = compact([...r1.messages, ...full.slice(500)], { budget: 4000 });
  assert.match(r2.digest, /## Earlier digest/);
  assert.equal(r2.messages.filter((m) => isObj(m) && typeof m.content === 'string' && m.content.startsWith(MARK)).length, 1);
});

test('a long history compacts in well under a second', () => {
  const chat = anthropicChat(1500); // about 1.4 million tokens of history
  const t0 = performance.now();
  const r = compact(chat, { budget: 8000 });
  const ms = performance.now() - t0;
  assert.ok(r.stats.inputTokens > 1_000_000, `only ${r.stats.inputTokens} tokens`);
  assert.ok(r.stats.outputTokens <= 8000);
  assert.ok(ms < 1000, `took ${ms.toFixed(0)} ms`);
});

test('estimateTokens is four characters a token', () => {
  assert.equal(estimateTokens(''), 0);
  assert.equal(estimateTokens('abcd'), 1);
  assert.equal(estimateTokens('abcde'), 2);
});

test('Claude Code transcripts convert to a message array', () => {
  const lines = [
    { parentUuid: null, type: 'user', uuid: 'u1', message: { role: 'user', content: 'Fix the login bug in auth.ts' } },
    { parentUuid: 'u1', type: 'assistant', uuid: 'a1', message: { id: 'msg_1', role: 'assistant', content: [{ type: 'text', text: 'Looking at auth.ts.' }] } },
    { parentUuid: 'a1', type: 'assistant', uuid: 'a2', message: { id: 'msg_1', role: 'assistant', content: [{ type: 'tool_use', id: 'tu1', name: 'Read', input: { file_path: '/app/auth.ts' } }] } },
    { parentUuid: 'a2', type: 'user', uuid: 'u2', message: { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'tu1', content: 'export function login() {}' }] } },
    { parentUuid: 'u2', type: 'assistant', uuid: 's1', isSidechain: true, message: { id: 'msg_s', role: 'assistant', content: [{ type: 'text', text: 'subagent chatter' }] } },
    { parentUuid: 'u2', type: 'user', uuid: 'c1', isCompactSummary: true, message: { role: 'user', content: 'This session is being continued from a previous conversation' } },
    { parentUuid: 'u2', type: 'assistant', uuid: 'a3', message: { id: 'msg_2', role: 'assistant', content: [{ type: 'text', text: 'Fixed.' }] } },
  ];
  const jsonl = lines.map((l) => JSON.stringify(l)).join('\n') + '\nnot json\n';
  const msgs = parseClaudeCode(jsonl) as unknown as Obj[];
  assert.equal(msgs.length, 4);
  assert.deepEqual(
    msgs.map((m) => m.role),
    ['user', 'assistant', 'user', 'assistant'],
  );
  // the two records of one assistant message are merged
  assert.equal((msgs[1]!.content as unknown[]).length, 2);
  assert.ok(!JSON.stringify(msgs).includes('subagent chatter'));
  assert.ok(!JSON.stringify(msgs).includes('being continued'));
  assert.deepEqual(fromClaudeCode(lines), msgs);
});

test('the timeline shows each request with lines of what was done and how it ended', () => {
  const r = compact(anthropicChat(60), { budget: 6000 });
  const d = r.digest;
  const timeline = d.slice(d.indexOf('## Timeline'), d.indexOf('## Files'));
  assert.match(timeline, /^\[t\d+\] USER: Request \d+: please make handler_\d+/m); // the person's own words open the block
  assert.match(timeline, /^ {2}= Done with module \d+: handler_\d+ now rejects empty input/m); // the closing reply, word for word
  assert.match(timeline, /^ {2}> /m); // at least one tool call line
  // every line under a request carries one of the four marks
  for (const line of timeline.split('\n').slice(2)) {
    if (line.length === 0) continue;
    assert.match(line, /^(\[t\d+\] (USER: |\(no new request\))| {2}[|>~=] | {2}USER: )/, line);
  }
});

test('the newest requests are covered more closely than the oldest', () => {
  const r = compact(anthropicChat(120), { budget: 6000 });
  const timeline = r.digest.slice(r.digest.indexOf('## Timeline'), r.digest.indexOf('## Files'));
  const shown = [...timeline.matchAll(/^\[t(\d+)\]/gm)].map((m) => Number(m[1]));
  assert.ok(shown.length >= 5);
  const covered = r.stats.turns;
  const newHalf = shown.filter((n) => n > covered / 2).length;
  assert.ok(newHalf > shown.length / 2, `only ${newHalf} of ${shown.length} shown requests are from the newer half`);
});

test('rebrief quotes the archived lines that match a new message, and nothing when none match', () => {
  const chat = anthropicChat(80);
  const r = compact(chat, { budget: 4000 });
  const b = rebrief(r.archive, 'what happened with handler_7 and ValidationError_7 in mod_7.ts?', { visible: r.messages });
  assert.ok(b.startsWith('<foldback-brief>') && b.endsWith('</foldback-brief>'));
  assert.match(b, /handler_7\b/);
  assert.match(b, /\[m\d+\.\d+\]/); // each quoted block names its original
  assert.ok(estimateTokens(b) <= 600);
  // the refs it prints resolve
  for (const m of b.matchAll(/\[(m\d+\.\d+)\]/g)) assert.ok(!recall(r.archive, { ref: m[1]! }).startsWith('There is no'), m[1]);
  assert.equal(rebrief(r.archive, 'zzqx unrelated wording entirely'), '');
  assert.equal(rebrief(r.archive, ''), '');
});

test('rebrief stays inside its size, is the same every time, and skips what is already visible', () => {
  const chat = anthropicChat(80);
  const r = compact(chat, { budget: 4000 });
  const q = 'the test for handler_78 fails on empty input';
  const small = rebrief(r.archive, q, { maxTokens: 120 });
  assert.ok(small.length > 0 && estimateTokens(small) <= 120, `${estimateTokens(small)} tokens`);
  assert.equal(rebrief(r.archive, q, { maxTokens: 120 }), small);
  // handler_78 is in the last turns, which the compacted messages still hold word for word
  const seen = rebrief(r.archive, q, { visible: r.messages });
  const lines = (t: string): string[] => t.split('\n').filter((l) => l.startsWith('  '));
  const visible = JSON.stringify(r.messages);
  for (const l of lines(seen)) assert.ok(!visible.includes(JSON.stringify(l.trim()).slice(1, 60)), `repeats a visible line: ${l}`);
});

test('a brief placed in front of an earlier message is not read as the person\'s words', () => {
  const chat = anthropicChat(30, false);
  const first = compact(chat, { budget: 3000 });
  const b = rebrief(first.archive, 'handler_3 and mod_3.ts again please');
  assert.ok(b.length > 0);
  const next = [...chat, { role: 'user', content: `${b}\n\nRequest 31: look at handler_3 again.` }, { role: 'assistant', content: 'Looked at handler_3: nothing to change.' }];
  for (let i = 32; i <= 60; i++) {
    next.push({ role: 'user', content: `Request ${i}: status of module ${i}?` }, { role: 'assistant', content: `Module ${i} is fine, nothing to do.` });
  }
  const r = compact(next, { budget: 3000 });
  assert.ok(!r.digest.includes('<foldback-brief>'));
  assert.ok(!r.digest.includes('Lines from earlier in this conversation'));
  // and a later brief does not quote the earlier brief back
  const again = rebrief(r.archive, 'handler_3 and mod_3.ts again please');
  assert.ok(!again.slice('<foldback-brief>'.length).includes('<foldback-brief>'));
});

test('keepFrom: the caller decides the cut, and what it keeps comes back as it was', () => {
  const chat = anthropicChat(40);
  const keepFrom = chat.findIndex((m) => typeof m.content === 'string' && m.content.startsWith('Request 36:'));
  const r = compact(chat, { budget: 3000, keepFrom });
  assert.equal(r.stats.compacted, true);
  // the system message, the digest, then the caller's own messages: the very same objects, nothing shortened
  assert.equal(r.messages[0], chat[0]);
  assert.equal(digestIndex(r.messages), 1);
  assert.equal(r.messages.length, 2 + chat.length - keepFrom);
  for (let i = keepFrom; i < chat.length; i++) assert.equal(r.messages[2 + i - keepFrom], chat[i]);
  // the timeline stops where the caller's part starts
  const timeline = r.digest.slice(0, r.digest.indexOf('\n## Files'));
  assert.match(timeline, /USER: Request 1:/);
  assert.match(timeline, /USER: Request 35:/);
  assert.doesNotMatch(timeline, /USER: Request 36:/);
  // the same again gives the same digest
  assert.equal(compact(chat, { budget: 3000, keepFrom }).digest, r.digest);
});

test('keepFrom: the budget is the size of the digest alone', () => {
  const chat = anthropicChat(60, false);
  const big = 'x'.repeat(400_000);
  const withBigTail = [...chat, { role: 'user', content: `Request 61: look at this log.\n${big}` }, { role: 'assistant', content: [{ type: 'text', text: 'Read it.' }] }];
  const r = compact(withBigTail, { budget: 4000, keepFrom: chat.length });
  // a kept part far bigger than the budget takes nothing from the digest
  assert.ok(estimateTokens(r.digest) <= 4000, `${estimateTokens(r.digest)} tokens`);
  assert.ok(estimateTokens(r.digest) > 2400, `${estimateTokens(r.digest)} tokens`);
  assert.equal(r.messages[r.messages.length - 2], withBigTail[withBigTail.length - 2]);
  // a small conversation is folded too: the caller asked for it
  const small = anthropicChat(3, false);
  const s = compact(small, { budget: 100_000, keepFrom: small.length - 2 });
  assert.equal(s.stats.compacted, true);
  assert.equal(s.messages.length, 3);
});

test('keepFrom: nothing before the cut means nothing to fold, and a cut past the end folds it all', () => {
  const chat = anthropicChat(12);
  for (const keepFrom of [0, 1, -5]) {
    const none = compact(chat, { budget: 2000, keepFrom });
    assert.equal(none.stats.compacted, false, `keepFrom ${keepFrom}`);
    assert.deepEqual(none.messages, chat);
    assert.equal(none.digest, '');
  }
  for (const keepFrom of [chat.length, chat.length + 50]) {
    const all = compact(chat, { budget: 2000, keepFrom });
    assert.equal(all.stats.compacted, true);
    assert.equal(all.messages.length, 2);
    assert.equal(digestIndex(all.messages), 1);
    assert.match(all.digest, /USER: Request 12:/);
  }
  // every ref of a digest made this way reads back
  const r = compact(chat, { budget: 2000, keepFrom: 40 });
  const refs = [...r.digest.slice(r.digest.indexOf('## Timeline')).matchAll(/\[(m\d+\.\d+|t\d+)\]/g)].map((m) => m[1]!);
  assert.ok(refs.length > 5);
  for (const ref of refs) assert.ok(!recall(r.archive, { ref }).startsWith('There is no'), ref);
});

test('rebrief can say what its lines were matched against', () => {
  const chat = anthropicChat(40);
  const r = compact(chat, { budget: 3000 });
  const q = 'what happened with handler_7 and ValidationError_7 in mod_7.ts?';
  assert.match(rebrief(r.archive, q), /that match the message below, found by rule/);
  const b = rebrief(r.archive, q, { against: 'the instructions given with /compact ("handler_7")' });
  assert.match(b, /that match the instructions given with \/compact \("handler_7"\), found by rule/);
  assert.doesNotMatch(b, /the message below/);
});
