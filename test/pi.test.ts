import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { estimateFoldTokens } from '../src/tokens.js';
import foldback, { fromPi, type PiApi, type PiContext, type PiEntry } from '../src/pi.js';

// The plug-in for pi, run against sessions built the way pi stores them. Nothing here needs pi
// itself; test/pi-real.test.ts runs the same plug-in inside the real thing.

type Obj = Record<string, unknown>;
const isObj = (v: unknown): v is Obj => typeof v === 'object' && v !== null && !Array.isArray(v);

/** A pi session: a list of entries with ids, each message in pi's own shape. */
class Session {
  entries: PiEntry[] = [];
  private n = 0;
  private calls = 0;

  add(type: string, rest: Obj): string {
    const id = `e${++this.n}`;
    const last = this.entries[this.entries.length - 1];
    this.entries.push({ type, id, parentId: last === undefined ? null : last.id, timestamp: '2026-01-01T00:00:00.000Z', ...rest });
    return id;
  }
  user(content: unknown): string {
    return this.add('message', { message: { role: 'user', content, timestamp: 0 } });
  }
  assistant(content: Obj[]): string {
    return this.add('message', { message: { role: 'assistant', content, api: 'anthropic-messages', provider: 'anthropic', model: 'm', stopReason: 'stop', timestamp: 0 } });
  }
  result(toolCallId: string, toolName: string, text: string, isError = false): string {
    return this.add('message', { message: { role: 'toolResult', toolCallId, toolName, content: [{ type: 'text', text }], isError, timestamp: 0 } });
  }
  bash(command: string, output: string, exitCode = 0, excludeFromContext = false): string {
    return this.add('message', { message: { role: 'bashExecution', command, output, exitCode, cancelled: false, truncated: false, excludeFromContext, timestamp: 0 } });
  }
  /** One request: the agent reads a file, edits it, runs its test and answers. Returns the id of the request's entry. */
  turn(i: number, failing = false): string {
    const first = this.user(`Request ${i}: fix the export bug in src/export_${i}.py and keep the tests green. The marker for this turn is ZEBRA-${i}.`);
    const a = `c${++this.calls}`;
    this.assistant([
      { type: 'thinking', thinking: `The bug is probably in the row offset of export_${i}.` },
      { type: 'text', text: `Reading the file for request ${i}.` },
      { type: 'toolCall', id: a, name: 'read', arguments: { path: `src/export_${i}.py` } },
    ]);
    const body = Array.from({ length: 60 }, (_, k) => `    line_${k} = rows[${k}] * ${i}  # filler ${'x'.repeat(40)}`).join('\n');
    this.result(a, 'read', `def export_${i}(rows):\n    secret_${i} = "QUOKKA-${i}"\n${body}`);
    const b = `c${++this.calls}`;
    this.assistant([{ type: 'toolCall', id: b, name: 'edit', arguments: { path: `src/export_${i}.py`, oldText: 'rows[0]', newText: 'rows[1]' } }]);
    this.result(b, 'edit', `Edited src/export_${i}.py`);
    const c = `c${++this.calls}`;
    this.assistant([{ type: 'toolCall', id: c, name: 'bash', arguments: { command: `pytest tests/test_export_${i}.py -q` } }]);
    this.result(c, 'bash', failing ? 'E   AssertionError: expected 3 rows, got 2\n1 failed in 0.4s' : '4 passed in 0.3s', failing);
    this.assistant([{ type: 'text', text: `Request ${i} is done: src/export_${i}.py now reads rows[1], and the tests ${failing ? 'fail on the row count' : 'pass'}.` }]);
    return first;
  }
}

type Handler = (event: unknown, ctx: PiContext) => unknown;
interface Loaded {
  handlers: Map<string, Handler>;
  tools: Obj[];
  commands: Map<string, { description: string; handler: (args: string, ctx: PiContext) => unknown }>;
}

/** Loads the plug-in the way pi does: calls its default export with pi's API. */
function load(): Loaded {
  const loaded: Loaded = { handlers: new Map(), tools: [], commands: new Map() };
  const api: PiApi = {
    on: (event, handler) => loaded.handlers.set(event, handler as Handler),
    registerTool: (tool) => void loaded.tools.push(tool),
    registerCommand: (name, options) => void loaded.commands.set(name, options),
  };
  foldback(api);
  return loaded;
}

interface Notes {
  ctx: PiContext;
  notes: { message: string; level?: string }[];
}
function contextOf(entries: () => PiEntry[], contextWindow = 200_000): Notes {
  const notes: { message: string; level?: string }[] = [];
  return {
    notes,
    ctx: { hasUI: true, ui: { notify: (message, level) => void notes.push({ message, level }) }, model: { contextWindow }, sessionManager: { getBranch: entries } },
  };
}

interface Compaction {
  summary: string;
  firstKeptEntryId: string;
  tokensBefore: number;
  details: { foldback: { v: number; messages: number; ms: number; digestTokens: number } };
}
/** What pi sends before it compacts, and what the plug-in hands back. */
function ask(loaded: Loaded, s: Session, firstKeptEntryId: string, ctx: PiContext, customInstructions?: string): Compaction | undefined {
  const event = {
    type: 'session_before_compact',
    preparation: { firstKeptEntryId, tokensBefore: 123_456, messagesToSummarize: [], turnPrefixMessages: [], isSplitTurn: false },
    branchEntries: s.entries,
    customInstructions,
    reason: 'manual',
    willRetry: false,
  };
  const out = loaded.handlers.get('session_before_compact')!(event, ctx);
  return isObj(out) ? (out.compaction as Compaction) : undefined;
}
/** What pi does with the answer: saves a compaction entry and tells its extensions. */
function save(loaded: Loaded, s: Session, c: Compaction, ctx: PiContext): void {
  const id = s.add('compaction', { summary: c.summary, firstKeptEntryId: c.firstKeptEntryId, tokensBefore: c.tokensBefore, details: c.details, fromHook: true });
  loaded.handlers.get('session_compact')!({ type: 'session_compact', compactionEntry: s.entries.find((e) => e.id === id), fromExtension: true }, ctx);
}

const timelineOf = (digest: string): string => digest.slice(digest.indexOf('## Timeline'), digest.indexOf('\n## Files'));

test('pi: a session reads as the conversation it was', () => {
  const s = new Session();
  s.add('model_change', { provider: 'anthropic', modelId: 'm' });
  s.add('message', { message: { role: 'system', content: 'You are pi.', timestamp: 0 } });
  const u = s.user([{ type: 'text', text: 'What is in this screenshot?' }, { type: 'image', data: 'AAAA', mimeType: 'image/png' }]);
  const a = s.assistant([
    { type: 'thinking', thinking: 'Looks like a stack trace.' },
    { type: 'text', text: 'Let me check the log.' },
    { type: 'toolCall', id: 'c1', name: 'read', arguments: { path: 'app.log' } },
  ]);
  const r = s.result('c1', 'read', 'ENOENT: no such file', true);
  s.add('usage', { usage: { input: 1 } });
  s.add('custom', { customType: 'my-extension-state', data: { secret: 'never shown' } });
  const b = s.add('branch_summary', { fromId: 'x', summary: 'Tried the Redis cache first; it was too slow.' });
  const c = s.add('custom_message', { customType: 'plan-mode', content: 'Plan mode is on.', display: true });

  const { messages, startOf } = fromPi(s.entries);
  assert.deepEqual(messages, [
    { role: 'user', content: [{ type: 'text', text: 'What is in this screenshot?' }, { type: 'image', source: { type: 'base64', media_type: 'image/png', data: '' } }] },
    {
      role: 'assistant',
      content: [
        { type: 'thinking', thinking: 'Looks like a stack trace.' },
        { type: 'text', text: 'Let me check the log.' },
        { type: 'tool_use', id: 'c1', name: 'read', input: { path: 'app.log' } },
      ],
    },
    { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'c1', content: [{ type: 'text', text: 'ENOENT: no such file' }], is_error: true }] },
    { role: 'assistant', content: [{ type: 'text', text: 'Summary of a branch this conversation came back from:\nTried the Redis cache first; it was too slow.' }] },
    { role: 'user', content: '<pi-message type="plan-mode">\nPlan mode is on.\n</pi-message>' },
  ]);
  // each entry knows where its messages start: that is how pi's "first kept entry" becomes a message
  const at = (id: string): number => startOf[s.entries.findIndex((e) => e.id === id)]!;
  assert.deepEqual([at(u), at(a), at(r), at(b), at(c)], [0, 1, 2, 3, 4]);
  assert.equal(startOf.length, s.entries.length);
  assert.ok(!JSON.stringify(messages).includes('never shown'));
});

test('pi: what was taken out of the model\'s view stays out, and an edit is read as edited', () => {
  const s = new Session();
  s.turn(1);
  const hidden = s.bash('cat .env', 'API_KEY=HIDDEN-FROM-MODEL', 0, true);
  const leaked = s.user('my password is HUNTER-2, use it for the deploy');
  s.assistant([{ type: 'text', text: 'Deployed.' }]);
  s.assistant([{ type: 'toolCall', id: 'big', name: 'read', arguments: { path: 'huge.log' } }]);
  const big = s.result('big', 'read', `PRUNED-AWAY ${'y'.repeat(5000)}`);
  s.add('context_edit', { targetId: big, replacement: { content: 'first version of the edit' } });
  s.add('context_edit', { targetId: leaked, replacement: null });
  s.add('context_edit', { targetId: big, replacement: { content: '[output cleared]' } });
  // a compaction's summary is not a message: what it stood for is still in the session, and that is read
  s.add('compaction', { summary: 'AN OLDER SUMMARY', firstKeptEntryId: leaked, tokensBefore: 10 });
  s.turn(2);

  const { messages, startOf } = fromPi(s.entries);
  const all = JSON.stringify(messages);
  for (const gone of ['HIDDEN-FROM-MODEL', 'cat .env', 'HUNTER-2', 'PRUNED-AWAY', 'first version of the edit', 'AN OLDER SUMMARY']) {
    assert.ok(!all.includes(gone), gone);
  }
  assert.ok(all.includes('[output cleared]'));
  assert.ok(all.includes('ZEBRA-1') && all.includes('ZEBRA-2'));
  // the last edit wins, and a string put in place of a tool result is one block of text, as pi reads it
  const edited = messages.find((m) => Array.isArray(m.content) && isObj(m.content[0]) && m.content[0].tool_use_id === 'big');
  assert.deepEqual(edited, { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'big', content: [{ type: 'text', text: '[output cleared]' }], is_error: false }] });
  // an entry that gives no message points at the next one that does
  const at = (id: string): number => startOf[s.entries.findIndex((e) => e.id === id)]!;
  assert.equal(at(hidden), at(leaked));
  assert.equal(at(leaked) + 1, at(big) - 1);
});

test('pi: a session that begins with a summary keeps it, since nothing else is left of that part', () => {
  const s = new Session();
  s.add('compaction', { summary: 'They chose Postgres over SQLite.', firstKeptEntryId: 'gone', tokensBefore: 10 });
  s.turn(1);
  const { messages } = fromPi(s.entries);
  assert.deepEqual(messages[0], { role: 'assistant', content: [{ type: 'text', text: 'Summary of the earlier conversation:\nThey chose Postgres over SQLite.' }] });
});

test('pi: foldback writes the summary pi asks for, up to the entry pi keeps from', () => {
  const s = new Session();
  const ids: string[] = [];
  for (let i = 1; i <= 30; i++) ids.push(s.turn(i, i === 5));
  const loaded = load();
  const { ctx } = contextOf(() => s.entries, 40_000);
  const keep = ids[26]!; // pi keeps requests 27 to 30 word for word
  const c = ask(loaded, s, keep, ctx);
  assert.ok(c !== undefined);

  // pi's own choices come back as they were given
  assert.equal(c.firstKeptEntryId, keep);
  assert.equal(c.tokensBefore, 123_456);
  // the summary is the digest, of everything before the kept entry and nothing after it
  assert.ok(c.summary.startsWith('<foldback v="1"'));
  assert.match(c.summary, /no model wrote it/);
  const timeline = timelineOf(c.summary);
  assert.match(timeline, /USER: Request 1: fix the export bug/);
  assert.match(timeline, /USER: Request 26:/);
  assert.doesNotMatch(timeline, /USER: Request 27:/);
  assert.match(c.summary, /## Errors\n.*AssertionError: expected 3 rows, got 2/s);
  assert.match(c.summary, /src\/export_5\.py/);
  // 8% of a 40,000-token window, and the digest stays inside it
  assert.ok(estimateFoldTokens(c.summary) <= 3200, `${estimateFoldTokens(c.summary)} tokens`);
  assert.ok(estimateFoldTokens(c.summary) > 1900, `${estimateFoldTokens(c.summary)} tokens`);
  // what it leaves on the entry: how much it folded and how long it took
  const mark = c.details.foldback;
  assert.equal(mark.v, 1);
  assert.equal(mark.messages, fromPi(s.entries).startOf[s.entries.findIndex((e) => e.id === keep)]);
  assert.ok(mark.ms >= 0 && mark.ms < 2000, `${mark.ms} ms`);
  assert.equal(mark.digestTokens, estimateFoldTokens(c.summary));
  // the same session gives the same summary
  assert.equal(ask(load(), s, keep, ctx)!.summary, c.summary);
});

test('pi: the size of the digest follows the model\'s window, or FOLDBACK_BUDGET', () => {
  const s = new Session();
  const ids: string[] = [];
  for (let i = 1; i <= 120; i++) ids.push(s.turn(i));
  const keep = ids[117]!;
  const size = (window: number | undefined): number => {
    const { ctx } = contextOf(() => s.entries);
    ctx.model = window === undefined ? undefined : { contextWindow: window };
    return estimateFoldTokens(ask(load(), s, keep, ctx)!.summary);
  };
  const small = size(20_000); // never under 3,000
  const mid = size(100_000); // 8% of the window
  const large = size(1_000_000); // never over 16,000
  assert.ok(small <= 3000 && small > 1800, `${small}`);
  assert.ok(mid <= 8000 && mid > 4800, `${mid}`);
  assert.ok(large <= 16_000 && large > mid, `${large}`);
  assert.equal(size(undefined), mid); // no model known: 8,000

  const before = process.env.FOLDBACK_BUDGET;
  try {
    process.env.FOLDBACK_BUDGET = '1200';
    const set = size(1_000_000);
    assert.ok(set <= 1200 && set > 700, `${set}`);
    process.env.FOLDBACK_BUDGET = 'lots';
    assert.equal(size(100_000), mid);
  } finally {
    if (before === undefined) delete process.env.FOLDBACK_BUDGET;
    else process.env.FOLDBACK_BUDGET = before;
  }
});

test('pi: a second compaction is built from the original messages again, never from the first digest', () => {
  const s = new Session();
  const ids: string[] = [];
  for (let i = 1; i <= 12; i++) ids.push(s.turn(i));
  const loaded = load();
  const { ctx } = contextOf(() => s.entries);
  const first = ask(loaded, s, ids[10]!, ctx)!;
  save(loaded, s, first, ctx);
  for (let i = 13; i <= 24; i++) ids.push(s.turn(i));
  const second = ask(loaded, s, ids[22]!, ctx)!;

  assert.equal(second.summary.indexOf('<foldback v=', 10), -1, 'the first digest is inside the second');
  const timeline = timelineOf(second.summary);
  assert.match(timeline, /USER: Request 1: fix the export bug/);
  assert.match(timeline, /USER: Request 22:/);
  assert.doesNotMatch(timeline, /USER: Request 23:/);
  // and it is the digest a session with no earlier compaction would get
  const plain = new Session();
  const plainIds: string[] = [];
  for (let i = 1; i <= 24; i++) plainIds.push(plain.turn(i));
  assert.equal(second.summary, ask(load(), plain, plainIds[22]!, contextOf(() => plain.entries).ctx)!.summary);
});

test('pi: a command the person ran is their turn, with the run and what came back under it', () => {
  const s = new Session();
  s.turn(1);
  s.bash('git status --short', ' M src/export_3.py\n?? notes/WOMBAT.txt');
  s.assistant([{ type: 'text', text: 'There is an untracked notes file.' }]);
  s.bash('npm run lint', 'error  Unexpected any  src/a.ts:3', 1);
  s.bash('cat .env', 'API_KEY=HIDDEN-FROM-MODEL', 0, true);
  const keep = s.turn(2);
  const c = ask(load(), s, keep, contextOf(() => s.entries).ctx)!;
  const timeline = timelineOf(c.summary);
  assert.match(timeline, /\[t2\] USER: !git status --short\n {2}> \$ git status --short → .*WOMBAT/);
  assert.match(timeline, /\[t3\] USER: !npm run lint\n {2}> \$ npm run lint ✗ .*Unexpected any/);
  assert.match(c.summary, /## Errors\n[^#]*Unexpected any/);
  assert.ok(!c.summary.includes('HIDDEN-FROM-MODEL') && !c.summary.includes('cat .env'));
});

test('pi: text an extension put in front of the model is not taken for a request, and can still be read back', async () => {
  const s = new Session();
  s.turn(1);
  s.add('custom_message', { customType: 'plan mode', content: [{ type: 'text', text: 'Plan mode is on. NUMBAT reminder.' }], display: true });
  s.assistant([{ type: 'text', text: 'Staying in plan mode.' }]);
  const keep = s.turn(2);
  const loaded = load();
  const { ctx } = contextOf(() => s.entries);
  const c = ask(loaded, s, keep, ctx)!;
  assert.doesNotMatch(c.summary, /USER: .*NUMBAT/);
  assert.doesNotMatch(c.summary, /USER: <pi-message/);
  save(loaded, s, c, ctx);
  const found = await recallWith(loaded, ctx, { query: 'NUMBAT reminder' });
  assert.match(found, /NUMBAT reminder/);
  assert.match(found, /pi-message type="plan-mode"/);
});

/** Calls the recall tool the way pi does, and gives back its text. */
async function recallWith(loaded: Loaded, ctx: PiContext, params: Obj): Promise<string> {
  const tool = loaded.tools.find((t) => t.name === 'foldback_recall');
  assert.ok(tool !== undefined, 'the recall tool is not registered');
  const out = (await (tool.execute as (...a: unknown[]) => Promise<unknown>)('call-1', params, undefined, undefined, ctx)) as { content: { type: string; text: string }[]; details: unknown };
  assert.equal(out.content.length, 1);
  assert.equal(out.content[0]!.type, 'text');
  assert.deepEqual(out.details, {});
  return out.content[0]!.text;
}

test('pi: the model gets a recall tool once there is a digest, and it reads back what was folded', async () => {
  const s = new Session();
  const ids: string[] = [];
  for (let i = 1; i <= 20; i++) ids.push(s.turn(i, i === 5));
  const loaded = load();
  const { ctx, notes } = contextOf(() => s.entries);
  assert.equal(loaded.tools.length, 0, 'no digest yet: nothing to read back, so no tool');

  const c = ask(loaded, s, ids[17]!, ctx)!;
  save(loaded, s, c, ctx);
  assert.equal(loaded.tools.length, 1);
  const tool = loaded.tools[0]!;
  assert.equal(tool.name, 'foldback_recall');
  assert.match(c.summary, /call the `foldback_recall` tool/);
  assert.ok(typeof tool.description === 'string' && tool.description.length > 40);
  assert.ok(isObj(tool.parameters) && tool.parameters.type === 'object' && isObj(tool.parameters.properties));
  // pi is told what happened, in plain numbers
  assert.equal(notes.length, 1);
  assert.match(notes[0]!.message, /^foldback folded \d+ messages into about [\d,]+ tokens in \d+ ms\. No model call\.$/);

  const run = (params: Obj): Promise<string> => recallWith(loaded, ctx, params);
  // the session went on after the compaction: the refs still count the messages as they were when it ran
  s.turn(21);
  s.add('context_edit', { targetId: s.entries[0]!.id, replacement: null });

  // a line only the folded file output holds
  assert.ok(!c.summary.includes('QUOKKA-2'));
  assert.match(await run({ query: 'QUOKKA-2' }), /secret_2 = "QUOKKA-2"/);
  // every ref the digest prints reads back
  const refs = [...c.summary.slice(c.summary.indexOf('## Timeline')).matchAll(/\[(m\d+\.\d+|t\d+)\]/g)].map((m) => m[1]!);
  assert.ok(refs.length > 10, `${refs.length} refs`);
  for (const ref of new Set(refs)) assert.ok(!(await run({ ref })).startsWith('There is no'), ref);
  // a ref of the failed test run gives the whole output
  const failed = /AssertionError: expected 3 rows, got 2 \[(m\d+\.\d+)\]/.exec(c.summary);
  assert.ok(failed !== null);
  assert.match(await run({ ref: failed[1]! }), /1 failed in 0\.4s/);

  // a second compaction does not register the tool again
  const again = ask(loaded, s, ids[19]!, ctx)!;
  save(loaded, s, again, ctx);
  assert.equal(loaded.tools.length, 1);
});

test('pi: the recall tool comes back with a session that already holds a digest, and only then', () => {
  const s = new Session();
  const ids: string[] = [];
  for (let i = 1; i <= 8; i++) ids.push(s.turn(i));
  const first = load();
  const { ctx } = contextOf(() => s.entries);

  // pi's own compaction: not foldback's, so no tool
  const own = s.add('compaction', { summary: 'The model wrote this.', firstKeptEntryId: ids[6]!, tokensBefore: 10 });
  first.handlers.get('session_compact')!({ compactionEntry: s.entries.find((e) => e.id === own), fromExtension: false }, ctx);
  first.handlers.get('session_start')!({ type: 'session_start', reason: 'resume' }, ctx);
  assert.equal(first.tools.length, 0);

  save(first, s, ask(first, s, ids[7]!, ctx)!, ctx);
  assert.equal(first.tools.length, 1);

  // pi is started again on the same session: a new load of the plug-in
  const resumed = load();
  assert.equal(resumed.tools.length, 0);
  resumed.handlers.get('session_start')!({ type: 'session_start', reason: 'resume' }, ctx);
  assert.equal(resumed.tools.length, 1);
  // a session that cannot be read yet is no reason to fail
  const broken = load();
  broken.handlers.get('session_start')!({}, { sessionManager: { getBranch: () => { throw new Error('no session'); } } });
  broken.handlers.get('session_tree')!({}, ctx);
  assert.equal(broken.tools.length, 1);
});

test('pi: instructions typed after /compact bring in the lines that match them', () => {
  const s = new Session();
  const ids: string[] = [];
  for (let i = 1; i <= 40; i++) ids.push(s.turn(i, i === 5));
  const { ctx } = contextOf(() => s.entries, 40_000);
  const plain = ask(load(), s, ids[38]!, ctx)!;
  const focused = ask(load(), s, ids[38]!, ctx, '  focus on secret_7 and QUOKKA-7 in export_7  ')!;

  assert.ok(focused.summary.startsWith(plain.summary), 'the digest itself is the same');
  const brief = focused.summary.slice(plain.summary.length);
  assert.match(brief, /^\n\n<foldback-brief>\nLines from earlier in this conversation that match the instructions given with \/compact \("focus on secret_7 and QUOKKA-7 in export_7"\)/);
  assert.match(brief, /secret_7 = "QUOKKA-7"/);
  assert.match(brief, /`foldback_recall` reads it in full/);
  assert.ok(brief.endsWith('</foldback-brief>'));
  assert.ok(estimateFoldTokens(brief) <= 1200, `${estimateFoldTokens(brief)} tokens`);
  // the size it reports is the whole summary's, brief included
  assert.equal(focused.details.foldback.digestTokens, estimateFoldTokens(focused.summary));
  assert.ok(focused.details.foldback.digestTokens > plain.details.foldback.digestTokens);
  // instructions that match nothing add nothing
  assert.equal(ask(load(), s, ids[38]!, ctx, 'zzqx unrelated wording entirely')!.summary, plain.summary);
  assert.equal(ask(load(), s, ids[38]!, ctx, '   ')!.summary, plain.summary);
});

test('pi: /foldback off hands compaction back to pi, /foldback on takes it again', () => {
  const s = new Session();
  const ids: string[] = [];
  for (let i = 1; i <= 8; i++) ids.push(s.turn(i));
  const loaded = load();
  const { ctx, notes } = contextOf(() => s.entries);
  const command = loaded.commands.get('foldback');
  assert.ok(command !== undefined && command.description.length > 10);

  command.handler('', ctx);
  assert.equal(notes[0]!.message, 'foldback writes the summary when pi compacts: no model call.');
  command.handler(' OFF ', ctx);
  assert.equal(notes[1]!.message, "foldback is off for this session: pi's model writes the summary.");
  assert.equal(ask(loaded, s, ids[6]!, ctx), undefined, 'off: pi gets no summary from foldback, so it writes its own');
  command.handler('on', ctx);
  const c = ask(loaded, s, ids[6]!, ctx);
  assert.ok(c !== undefined);
  save(loaded, s, c, ctx);
  command.handler('', ctx);
  assert.match(notes[notes.length - 1]!.message, /^foldback writes the summary when pi compacts: no model call\. The last compaction was foldback's: \d+ messages, about [\d,]+ tokens, \d+ ms\.$/);
  s.add('compaction', { summary: 'The model wrote this.', firstKeptEntryId: ids[7]!, tokensBefore: 10 });
  command.handler('anything else', ctx);
  assert.match(notes[notes.length - 1]!.message, /The last compaction was the model's\.$/);
});

test('pi: when foldback has nothing to give, pi\'s own compaction runs', () => {
  const s = new Session();
  const ids: string[] = [];
  for (let i = 1; i <= 6; i++) ids.push(s.turn(i));
  const loaded = load();
  const { ctx, notes } = contextOf(() => s.entries);

  // nothing before the entry pi keeps from
  assert.equal(ask(loaded, s, ids[0]!, ctx), undefined);
  assert.equal(notes.length, 0);

  // a session it cannot read: it says so and steps aside
  const event = {
    preparation: { firstKeptEntryId: ids[4]!, tokensBefore: 1 },
    get branchEntries(): PiEntry[] {
      throw new Error('session file is locked');
    },
  };
  assert.equal(loaded.handlers.get('session_before_compact')!(event, ctx), undefined);
  assert.equal(notes.length, 1);
  assert.equal(notes[0]!.level, 'warning');
  assert.match(notes[0]!.message, /^foldback could not fold this session \(session file is locked\)\. pi's own compaction runs\.$/);

  // with nobody to tell (pi -p, JSON mode) it stays quiet, and a failing notice breaks nothing
  const quiet: PiContext = { hasUI: false, ui: { notify: () => assert.fail('notified with no UI') }, sessionManager: { getBranch: () => s.entries } };
  assert.equal(loaded.handlers.get('session_before_compact')!(event, quiet), undefined);
  const c = ask(loaded, s, ids[4]!, quiet)!;
  save(loaded, s, c, quiet);
  const throwing: PiContext = { ui: { notify: () => { throw new Error('no terminal'); } }, sessionManager: { getBranch: () => s.entries } };
  save(loaded, s, ask(loaded, s, ids[5]!, throwing)!, throwing);

  // an entry to keep from that is not in the session: not something to guess at
  assert.equal(ask(load(), s, 'not-an-entry', ctx), undefined);
});

test('pi: the package tells pi where the plug-in is', () => {
  const pkg = JSON.parse(readFileSync(new URL('../../package.json', import.meta.url), 'utf8')) as Obj;
  assert.deepEqual((pkg.pi as Obj).extensions, ['./dist/pi.js']);
  assert.match(String((pkg.pi as Obj).image), /^https:\/\/raw\.githubusercontent\.com\/parratt-labs\/foldback\/main\/docs\/.+\.png$/);
  assert.ok((pkg.keywords as string[]).includes('pi-package'), 'pi lists packages by this keyword');
  assert.deepEqual((pkg.exports as Obj)['./pi'], { types: './dist/pi.d.ts', default: './dist/pi.js' });
  assert.ok((pkg.files as string[]).includes('dist'));
  // it installs nothing of its own and asks nothing of pi's packages
  assert.equal(pkg.dependencies, undefined);
  const source = readFileSync(new URL('../../src/pi.ts', import.meta.url), 'utf8');
  assert.doesNotMatch(source, /from '@/);
});
