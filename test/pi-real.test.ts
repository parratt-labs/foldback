import assert from 'node:assert/strict';
import { cpSync, existsSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { fromPi, type PiEntry } from '../src/pi.js';

// foldback inside the real pi. pi loads it as an installed package, through its own package
// loading, and is then asked to compact a session. No model is called and no key is needed.
//
// pi is not a dependency of foldback (it is large, and needs Node 22.19 or later), so this file
// runs only where pi is installed beside it:
//
//   npm install --no-save @earendil-works/pi-coding-agent
//
// REQUIRE_PI=1 makes a missing pi a failure, not a skip: the CI job that installs pi sets it.
// FOLDBACK_PACKAGE_DIR points the test at an unpacked foldback package (what `npm pack` makes);
// without it the test lays out this build the way the published package is laid out.

type Obj = Record<string, unknown>;
/* eslint-disable @typescript-eslint/no-explicit-any */
type Pi = any;

const PI_PACKAGE = '@earendil-works/pi-coding-agent';
let pi: Pi;
let why = '';
try {
  pi = await import(PI_PACKAGE as string);
} catch (e) {
  why = `pi is not installed here (${e instanceof Error ? e.message.split('\n')[0] : String(e)})`;
}
if (pi === undefined && process.env.REQUIRE_PI === '1') throw new Error(`REQUIRE_PI=1, but ${why}`);
const skip = pi === undefined ? why : false;

/** The folder pi is told to load foldback from. */
function packageDir(): string {
  const given = process.env.FOLDBACK_PACKAGE_DIR;
  if (given !== undefined && given.length > 0) {
    assert.ok(existsSync(join(given, 'package.json')), `FOLDBACK_PACKAGE_DIR has no package.json: ${given}`);
    return given;
  }
  const dir = mkdtempSync(join(tmpdir(), 'foldback-as-pi-package-'));
  const pkg = JSON.parse(readFileSync(new URL('../../package.json', import.meta.url), 'utf8')) as Obj;
  cpSync(fileURLToPath(new URL('../src/', import.meta.url)), join(dir, 'dist'), { recursive: true });
  writeFileSync(join(dir, 'package.json'), JSON.stringify({ name: pkg.name, version: pkg.version, type: pkg.type, keywords: pkg.keywords, pi: pkg.pi }));
  return dir;
}

/** A pi session of its own, with foldback installed and nothing else. */
async function start(): Promise<{ session: Pi; sm: Pi; events: string[]; loadedFrom: string[]; turn: (i: number, failing?: boolean) => void }> {
  const agentDir = mkdtempSync(join(tmpdir(), 'pi-agent-'));
  const cwd = mkdtempSync(join(tmpdir(), 'pi-cwd-'));
  const dir = packageDir();
  const modelRuntime = await pi.ModelRuntime.create({ authPath: join(agentDir, 'auth.json'), modelsPath: join(agentDir, 'models.json') });
  const known = modelRuntime.getModel('anthropic', 'claude-sonnet-4-6') ?? modelRuntime.getAllModels()[0];
  assert.ok(known !== undefined, 'pi knows no model at all');
  // Nothing here may reach a model, key or no key: the one time pi wants one (foldback switched
  // off), it gets an address on this machine where nothing listens.
  const model = { ...known, baseUrl: 'http://127.0.0.1:9' };

  const sm = pi.SessionManager.inMemory(cwd);
  const settingsManager = pi.SettingsManager.inMemory({
    packages: [dir],
    retry: { enabled: false },
    compaction: { enabled: true, reserveTokens: 16384, keepRecentTokens: 3000 },
  });
  const resourceLoader = new pi.DefaultResourceLoader({ cwd, agentDir, settingsManager });
  await resourceLoader.reload();
  const loaded = resourceLoader.getExtensions();
  assert.deepEqual(loaded.errors, []);
  const { session } = await pi.createAgentSession({ cwd, agentDir, model, thinkingLevel: 'off', modelRuntime, resourceLoader, sessionManager: sm, settingsManager });
  const events: string[] = [];
  session.subscribe((e: { type: string; errorMessage?: string }) => {
    if (e.type.startsWith('compaction')) events.push(e.type + (e.errorMessage ? ` ${e.errorMessage}` : ''));
  });

  const usage = { input: 10, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: 20, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } };
  let t = Date.now() - 1e6;
  let call = 0;
  const assistant = (content: Obj[], stopReason = 'stop'): void =>
    void sm.appendMessage({ role: 'assistant', content, api: model.api, provider: model.provider, model: model.id, usage, stopReason, timestamp: t++ });
  const result = (id: string, name: string, text: string, isError = false): void =>
    void sm.appendMessage({ role: 'toolResult', toolCallId: id, toolName: name, content: [{ type: 'text', text }], isError, timestamp: t++ });
  const turn = (i: number, failing = false): void => {
    sm.appendMessage({ role: 'user', content: `Request ${i}: fix the export bug in src/export_${i}.py and keep the tests green. The marker for this turn is ZEBRA-${i}.`, timestamp: t++ });
    const a = `c${++call}`;
    assistant([{ type: 'text', text: `Reading the file for request ${i}.` }, { type: 'toolCall', id: a, name: 'read', arguments: { path: `src/export_${i}.py` } }], 'toolUse');
    const body = Array.from({ length: 60 }, (_, k) => `    line_${k} = rows[${k}] * ${i}  # filler ${'x'.repeat(40)}`).join('\n');
    result(a, 'read', `def export_${i}(rows):\n    secret_${i} = "QUOKKA-${i}"\n${body}`);
    const b = `c${++call}`;
    assistant([{ type: 'toolCall', id: b, name: 'edit', arguments: { path: `src/export_${i}.py`, oldText: 'rows[0]', newText: 'rows[1]' } }], 'toolUse');
    result(b, 'edit', `Edited src/export_${i}.py`);
    const c = `c${++call}`;
    assistant([{ type: 'toolCall', id: c, name: 'bash', arguments: { command: `pytest tests/test_export_${i}.py -q` } }], 'toolUse');
    result(c, 'bash', failing ? 'E   AssertionError: expected 3 rows, got 2\n1 failed in 0.4s' : '4 passed in 0.3s', failing);
    assistant([{ type: 'text', text: `Request ${i} is done: src/export_${i}.py now reads rows[1], and the tests ${failing ? 'fail on the row count' : 'pass'}.` }]);
  };
  return { session, sm, events, loadedFrom: loaded.extensions.map((e: { path: string }) => e.path), turn };
}

const compactions = (sm: Pi): Pi[] => sm.getEntries().filter((e: PiEntry) => e.type === 'compaction');
const timelineOf = (digest: string): string => digest.slice(digest.indexOf('## Timeline'), digest.indexOf('\n## Files'));
/** Everything pi now puts in front of the model, as one string. */
const inView = (sm: Pi): string => JSON.stringify(sm.buildSessionContext().messages);
const recallIn = async (session: Pi, sm: Pi, params: Obj): Promise<string> => {
  const tool = session.getToolDefinition('foldback_recall');
  assert.ok(tool !== undefined, 'pi has no recall tool');
  const out = await tool.execute('call-1', params, undefined, undefined, { sessionManager: sm });
  return out.content[0].text as string;
};

test('real pi: it loads foldback as a package, and foldback writes the summary when pi compacts', { skip }, async () => {
  const { session, sm, events, loadedFrom, turn } = await start();
  try {
    assert.equal(loadedFrom.length, 1);
    assert.match(loadedFrom[0]!, /dist[\\/]pi\.js$/);
    assert.ok(session.extensionRunner.getCommand('foldback') !== undefined, 'the /foldback command is not registered');
    assert.ok(!session.getActiveToolNames().includes('foldback_recall'), 'no digest yet, so no recall tool');

    for (let i = 1; i <= 16; i++) turn(i, i === 5);
    const before = sm.getEntries().length;
    const t0 = performance.now();
    const result = await session.compact();
    const took = performance.now() - t0;

    // pi saved one compaction, marked as an extension's, and it is the digest
    assert.deepEqual(events, ['compaction_start', 'compaction_end']);
    assert.equal(sm.getEntries().length, before + 1);
    const [entry] = compactions(sm);
    assert.equal(entry.fromHook, true);
    assert.ok(entry.summary.startsWith('<foldback v="1"'));
    assert.equal(result.summary, entry.summary);
    assert.equal(entry.details.foldback.v, 1);
    assert.ok(took < 3000, `pi's whole compaction took ${Math.round(took)} ms`);

    // what the model sees next: the digest, then the messages pi kept, word for word
    const context = sm.buildSessionContext().messages;
    assert.equal(context[0].role, 'compactionSummary');
    assert.equal(context[0].summary, entry.summary);
    assert.ok(context.length > 3 && context.length < before, `${context.length} messages in view`);
    // no request fell between the two: each is in the digest's timeline, or still in view
    const timeline = timelineOf(entry.summary);
    const kept = JSON.stringify(context.slice(1));
    let folded = 0;
    for (let i = 1; i <= 16; i++) {
      const inDigest = timeline.includes(`ZEBRA-${i}.`);
      assert.ok(inDigest || kept.includes(`ZEBRA-${i}.`), `request ${i} is in neither the digest nor the kept messages`);
      if (inDigest) folded++;
    }
    assert.ok(folded >= 10 && folded < 16, `${folded} of 16 requests folded`);
    // the digest counts exactly the messages before the entry pi keeps from
    const entries = sm.getEntries().slice(0, before) as PiEntry[];
    const { startOf } = fromPi(entries);
    assert.equal(entry.details.foldback.messages, startOf[entries.findIndex((e) => e.id === entry.firstKeptEntryId)]);
    assert.match(entry.summary, /## Errors\n[^#]*AssertionError: expected 3 rows, got 2/);

    // from now on the model can read back what was folded
    assert.ok(session.getActiveToolNames().includes('foldback_recall'));
    assert.ok(!entry.summary.includes('QUOKKA-2') && !inView(sm).includes('QUOKKA-2'));
    assert.match(await recallIn(session, sm, { query: 'QUOKKA-2' }), /secret_2 = "QUOKKA-2"/);
    const ref = /read src\/export_1\.py \[(m\d+\.\d+)\]/.exec(entry.summary);
    assert.ok(ref !== null);
    assert.match(await recallIn(session, sm, { ref: ref[1]! }), /def export_1\(rows\):/);
  } finally {
    session.dispose();
  }
});

test('real pi: commands the person ran, hidden ones, extension messages and edits of old entries', { skip }, async () => {
  const { session, sm, turn } = await start();
  try {
    for (let i = 1; i <= 3; i++) turn(i);
    let t = Date.now() - 5e5;
    sm.appendMessage({ role: 'bashExecution', command: 'git status --short', output: ' M src/export_3.py\n?? notes/WOMBAT.txt', exitCode: 0, cancelled: false, truncated: false, timestamp: t++ });
    sm.appendMessage({ role: 'bashExecution', command: 'cat .env', output: 'HIDDEN_FROM_MODEL=tapir-93', exitCode: 0, cancelled: false, truncated: false, excludeFromContext: true, timestamp: t++ });
    sm.appendCustomMessageEntry('plan-mode', 'Plan mode is on. NUMBAT reminder from an extension.', true);
    const leaked = sm.appendMessage({ role: 'user', content: 'my password is HUNTER-2, use it for the deploy', timestamp: t++ });
    sm.appendContextEdit(leaked, null);
    for (let i = 4; i <= 14; i++) turn(i);
    await session.compact();

    const [entry] = compactions(sm);
    assert.equal(entry.fromHook, true);
    const timeline = timelineOf(entry.summary);
    assert.match(timeline, /USER: !git status --short\n {2}> \$ git status --short → .*WOMBAT/);
    assert.doesNotMatch(entry.summary, /USER: .*NUMBAT/);
    for (const gone of ['tapir-93', 'cat .env', 'HUNTER-2']) {
      assert.ok(!entry.summary.includes(gone), `${gone} is in the digest`);
      assert.ok(!inView(sm).includes(gone), `${gone} is in the model's view`);
    }
    // and the model cannot read them back either
    assert.ok(!(await recallIn(session, sm, { query: 'HIDDEN_FROM_MODEL' })).includes('tapir-93'));
    assert.ok(!(await recallIn(session, sm, { query: 'password for the deploy' })).includes('HUNTER-2'));
    assert.match(await recallIn(session, sm, { query: 'NUMBAT reminder' }), /NUMBAT reminder from an extension/);
  } finally {
    session.dispose();
  }
});

test('real pi: a second compaction, /compact with instructions, and /foldback off and on', { skip }, async () => {
  const { session, sm, events, turn } = await start();
  try {
    for (let i = 1; i <= 14; i++) turn(i, i === 5);
    await session.compact();
    for (let i = 15; i <= 30; i++) turn(i);
    await session.compact('focus on secret_7 and QUOKKA-7 in export_7');
    assert.equal(compactions(sm).length, 2);
    const second = compactions(sm)[1];
    assert.equal(second.fromHook, true);
    // built from the original messages again: the first digest is not inside the second
    assert.equal(second.summary.indexOf('<foldback v=', 10), -1);
    assert.match(timelineOf(second.summary), /USER: Request 1: fix the export bug/);
    assert.match(timelineOf(second.summary), /USER: Request 20:/);
    assert.ok(second.details.foldback.messages > compactions(sm)[0].details.foldback.messages);
    // the instructions brought in the lines that match them
    assert.match(second.summary, /<foldback-brief>\nLines from earlier in this conversation that match the instructions given with \/compact \("focus on secret_7 and QUOKKA-7 in export_7"\)/);
    assert.match(second.summary.slice(second.summary.indexOf('<foldback-brief>')), /secret_7 = "QUOKKA-7"/);
    // refs from before the first compaction still read back
    assert.match(await recallIn(session, sm, { ref: 'm2.0' }), /secret_1 = "QUOKKA-1"/);

    // off: pi goes to its own model, which here cannot be reached, and saves nothing
    for (let i = 31; i <= 40; i++) turn(i);
    const notes: string[] = [];
    const ctx = { hasUI: true, ui: { notify: (m: string) => void notes.push(m) }, sessionManager: sm };
    const command = session.extensionRunner.getCommand('foldback');
    await command.handler('off', ctx);
    assert.match(notes[0]!, /^foldback is off for this session: pi's model writes the summary\. The last compaction was foldback's: \d+ messages, about [\d,]+ tokens, \d+ ms\.$/);
    events.length = 0;
    await assert.rejects(session.compact(), 'with foldback off, pi must ask its own model');
    assert.equal(compactions(sm).length, 2);
    assert.equal(events[0], 'compaction_start');

    // on: foldback's again
    await command.handler('on', ctx);
    await session.compact();
    assert.equal(compactions(sm).length, 3);
    assert.equal(compactions(sm)[2].fromHook, true);
    assert.match(timelineOf(compactions(sm)[2].summary), /USER: Request 35:/);
  } finally {
    session.dispose();
  }
});
