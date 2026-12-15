import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, realpathSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { eachLine, eachLineWith } from '../src/session.js';
import { anthropicChat } from './helpers.js';

type Obj = Record<string, unknown>;

const CLI = fileURLToPath(new URL('../src/cli.js', import.meta.url));
const scratch = (): string => realpathSync(mkdtempSync(join(tmpdir(), 'foldback-cli-')));

interface Ran {
  out: string;
  err: string;
  code: number | null;
}

function run(args: string[], options: { cwd?: string; config?: string; input?: string; session?: string } = {}): Ran {
  // the tests may themselves be run from inside a Claude Code session: its name is not passed on
  const { CLAUDE_CODE_SESSION_ID: _own, ...env } = process.env;
  const r = spawnSync(process.execPath, [CLI, ...args], {
    encoding: 'utf8',
    cwd: options.cwd,
    input: options.input ?? '',
    maxBuffer: 1 << 28,
    env: {
      ...env,
      CLAUDE_CONFIG_DIR: options.config ?? join(scratch(), 'none'),
      ...(options.session !== undefined ? { CLAUDE_CODE_SESSION_ID: options.session } : {}),
    },
  });
  return { out: r.stdout, err: r.stderr, code: r.status };
}

// ---------- transcripts the way Claude Code writes them ----------

let serial = 0;
const id = (): string => `00000000-0000-4000-8000-${String(++serial).padStart(12, '0')}`;
const at = (minute: number): string => new Date(Date.UTC(2026, 0, 1, 12, minute)).toISOString();
const base = (minute: number): Obj => ({ parentUuid: null, isSidechain: false, uuid: id(), timestamp: at(minute), sessionId: 's', version: '2.1.0' });
const said = (text: string, minute = 0): Obj => ({ ...base(minute), type: 'user', message: { role: 'user', content: text } });
const replied = (text: string, minute = 0): Obj => ({
  ...base(minute),
  type: 'assistant',
  message: { id: `msg_${serial}`, role: 'assistant', content: [{ type: 'text', text }] },
});
const marker = (cut: string, kept: string[], ms: number, minute: number, meta: Obj = {}): Obj => ({
  ...base(minute),
  logicalParentUuid: cut,
  type: 'system',
  subtype: 'compact_boundary',
  content: 'Conversation compacted',
  compactMetadata: { trigger: 'auto', preTokens: 150_000 + minute, durationMs: ms, preservedMessages: { uuids: kept }, ...meta },
});
const summary = (minute: number): Obj => ({ ...said('SUMMARY-WRITTEN-BY-THE-MODEL of everything so far.', minute), isCompactSummary: true });
const bookkeeping: Obj[] = [{ type: 'custom-title', customTitle: 'a session' }, { type: 'file-history-snapshot', snapshot: {} }];
const write = (file: string, records: Obj[]): void => writeFileSync(file, records.map((r) => JSON.stringify(r)).join('\n') + '\n');
const stamp = (file: string, minute: number): void => {
  const t = new Date(Date.UTC(2026, 0, 1, 12, minute));
  utimesSync(file, t, t);
};

// ---------- folding a file ----------

test('the command folds a chat file: the digest, then the newest messages, the same every time', () => {
  const dir = scratch();
  const file = join(dir, 'chat.json');
  writeFileSync(file, JSON.stringify(anthropicChat(30)));
  const a = run([file, '--budget', '3000']);
  assert.equal(a.code, 0, a.err);
  assert.ok(a.out.startsWith('<foldback v="1"'), 'the digest comes first');
  assert.ok(a.out.includes('\n## Timeline\n'));
  assert.ok(a.out.includes('</foldback>\n\n'), 'the newest messages follow the digest');
  assert.match(a.err, /^foldback folded \d+ messages \(about [\d.]+k tokens\) into about [\d.]+k tokens in [\d.]+ ms\. No model call\.\n/);
  // with no recall tool to call, the digest says how to read a ref from a shell
  assert.ok(a.out.includes(`run \`npx foldback recall ${JSON.stringify(file)} t12\``), 'the digest names the file to recall from');
  assert.ok(!a.out.includes('call the `recall` tool'));
  assert.equal(run([file, '--budget', '3k']).out, a.out);
});

test('--json prints messages a model can be sent, and --stats prints the numbers only', () => {
  const dir = scratch();
  const file = join(dir, 'chat.json');
  const chat = anthropicChat(30);
  writeFileSync(file, JSON.stringify({ model: 'any', messages: chat }));
  const j = run([file, '--budget', '3000', '--json']);
  assert.equal(j.code, 0, j.err);
  const messages = JSON.parse(j.out) as Obj[];
  assert.ok(messages.length < chat.length);
  assert.equal(messages[0]!.role, 'system', 'the system message stays in front');
  assert.ok(String(messages[1]!.content).startsWith('<foldback v="1"'));
  assert.ok(j.out.length < JSON.stringify(chat).length / 4);

  const s = run([file, '--budget', '3000', '--stats']);
  assert.equal(s.code, 0, s.err);
  assert.match(s.out, /^foldback folded \d+ messages/);
  assert.ok(s.out.includes(`Read 1 file (`) && s.out.includes(file));
  assert.ok(!s.out.includes('<foldback'));
  assert.equal(s.err, '');
});

test('a chat that already fits is printed as it is', () => {
  const dir = scratch();
  const file = join(dir, 'short.json');
  writeFileSync(file, JSON.stringify([{ role: 'user', content: 'Which port does the dev server use?' }, { role: 'assistant', content: 'Port 5173.' }]));
  const r = run([file]);
  assert.equal(r.code, 0, r.err);
  assert.equal(r.out, 'USER: Which port does the dev server use?\n\nASSISTANT: Port 5173.\n');
  assert.match(r.err, /already fits in 20,000\. Nothing was folded\./);
});

test('a chat on standard input is folded with no refs, since there is no file to read them back from', () => {
  const r = run(['-', '--budget', '3000'], { input: JSON.stringify(anthropicChat(30)) });
  assert.equal(r.code, 0, r.err);
  assert.ok(r.out.startsWith('<foldback v="1"'));
  assert.ok(!r.out.includes('Refs in brackets'));
  assert.ok(!/\[m\d+(\.\d+)?\]/.test(r.out), 'no refs to messages');
  const lines = anthropicChat(30).map((m) => JSON.stringify(m)).join('\n');
  const byLine = run(['-', '--budget', '3000'], { input: lines });
  assert.equal(byLine.code, 0, byLine.err);
  assert.equal(byLine.out, r.out, 'one JSON message a line reads the same');
});

// ---------- Claude Code sessions ----------

test('a continued Claude Code session is read whole: the earlier file, no summary, nothing twice', () => {
  const config = scratch();
  const dir = join(config, 'projects', '-work-app');
  mkdirSync(dir, { recursive: true });
  const first = [said('ALPHA: the export times out.', 1), replied('Looking at the export.', 2), said('BETA: keep the tests green.', 3), replied('KEPT-ONE tests are green.', 4)];
  const left = [said('ABANDONED: this was typed after the cut.', 5)];
  write(join(dir, 'a.jsonl'), [...bookkeeping, ...first, ...left]);
  const cut = first[3]!.uuid as string;
  const kept = [first[2]!, first[3]!];
  const later = [said('GAMMA: now stream the file.', 8), replied('Streaming it in chunks.', 9)];
  write(join(dir, 'b.jsonl'), [
    ...bookkeeping,
    marker(cut, kept.map((r) => r.uuid as string), 150_000, 6),
    summary(6),
    ...kept,
    // a resumed session repeats records the kept list does not name
    later[0]!,
    ...later,
    { ...replied('a sub-agent at work', 9), isSidechain: true },
  ]);
  // a file that only holds a copy of the cut message must not be taken for the earlier file
  write(join(dir, 'c.jsonl'), [...bookkeeping, marker(cut, [cut], 90_000, 7), summary(7), first[3]!, said('DELTA: another branch.', 10)]);
  stamp(join(dir, 'a.jsonl'), 5);
  stamp(join(dir, 'c.jsonl'), 6);
  stamp(join(dir, 'b.jsonl'), 9);

  const r = run([join(dir, 'b.jsonl'), '--json'], { config });
  assert.equal(r.code, 0, r.err);
  const texts = (JSON.parse(r.out) as Obj[]).map((m) => (typeof m.content === 'string' ? m.content : ((m.content as Obj[])[0]!.text as string)));
  assert.deepEqual(texts, [
    'ALPHA: the export times out.',
    'Looking at the export.',
    'BETA: keep the tests green.',
    'KEPT-ONE tests are green.',
    'GAMMA: now stream the file.',
    'Streaming it in chunks.',
  ]);
  assert.ok(r.err.includes('Read 2 files ('));

  // the earlier file gone: what is left is still read, the kept messages included
  const lone = scratch();
  mkdirSync(join(lone, 'projects', '-work-app'), { recursive: true });
  const only = join(lone, 'projects', '-work-app', 'b.jsonl');
  write(only, [marker(cut, kept.map((k) => k.uuid as string), 150_000, 6), summary(6), ...kept, ...later]);
  const l = run([only, '--json'], { config: lone });
  assert.equal(l.code, 0, l.err);
  assert.equal((JSON.parse(l.out) as Obj[]).length, 4);
  assert.ok(!l.out.includes('SUMMARY-WRITTEN-BY-THE-MODEL'));
});

test('--last takes the newest session started in this folder, failing that in a folder above, failing that on the machine', () => {
  const config = scratch();
  const cwd = scratch();
  const here = join(config, 'projects', cwd.replace(/[^A-Za-z0-9]/g, '-'));
  const other = join(config, 'projects', '-somewhere-else');
  mkdirSync(join(here, 'older', 'subagents'), { recursive: true });
  mkdirSync(other, { recursive: true });
  write(join(here, 'older.jsonl'), [said('OLDER session here.', 1), replied('ok', 1)]);
  write(join(here, 'newer.jsonl'), [said('NEWER session here.', 2), replied('ok', 2)]);
  write(join(here, 'older', 'subagents', 'agent-1.jsonl'), [{ ...said('a sub-agent transcript', 30), isSidechain: true }]);
  write(join(other, 'elsewhere.jsonl'), [said('NEWEST on the machine.', 3), replied('ok', 3)]);
  stamp(join(here, 'older.jsonl'), 1);
  stamp(join(here, 'newer.jsonl'), 2);
  stamp(join(here, 'older', 'subagents', 'agent-1.jsonl'), 30);
  stamp(join(other, 'elsewhere.jsonl'), 3);

  const r = run(['--last'], { config, cwd });
  assert.equal(r.code, 0, r.err);
  assert.ok(r.out.startsWith('USER: NEWER session here.'));
  assert.ok(r.err.includes(join(here, 'newer.jsonl')));
  assert.ok(!r.err.includes('No session was started in this folder'));

  // run from a folder below the one the session was started in
  const below = join(cwd, 'packages', 'api');
  mkdirSync(below, { recursive: true });
  const deeper = run(['--last'], { config, cwd: below });
  assert.equal(deeper.code, 0, deeper.err);
  assert.ok(deeper.out.startsWith('USER: NEWER session here.'));
  assert.ok(deeper.err.includes(`No session was started in this folder, so this is the newest one from ${cwd}.`));

  const away = run(['--last'], { config, cwd: scratch() });
  assert.equal(away.code, 0, away.err);
  assert.ok(away.out.startsWith('USER: NEWEST on the machine.'));
  assert.ok(away.err.includes('so this is the newest one on this machine.'));

  // Run from inside a Claude Code session, the command takes that session, newest or not, from any folder
  for (const from of [cwd, scratch()]) {
    const inside = run(['--last'], { config, cwd: from, session: 'older' });
    assert.equal(inside.code, 0, inside.err);
    assert.ok(inside.out.startsWith('USER: OLDER session here.'));
    assert.ok(inside.err.includes('This is the Claude Code session the command was run from.'));
  }
  // a session name with no transcript behind it, or one that is not a name at all, changes nothing
  for (const session of ['no-such-session', '../older']) {
    const unknown = run(['--last'], { config, cwd, session });
    assert.ok(unknown.out.startsWith('USER: NEWER session here.'), session);
  }

  const none = run(['--last'], { config: join(scratch(), 'empty'), cwd });
  assert.equal(none.code, 1);
  assert.match(none.err, /^No Claude Code sessions found in /);
});

test('waits adds up each recorded compaction once', () => {
  const config = scratch();
  const one = join(config, 'projects', '-one');
  const two = join(config, 'projects', '-two');
  mkdirSync(one, { recursive: true });
  mkdirSync(two, { recursive: true });
  const first = marker('x', [], 100_000, 1);
  const second = marker('x', [], 200_000, 2);
  write(join(one, 'a.jsonl'), [said('The words "compact_boundary" in a message are not a compaction.', 0), first, summary(1), said('carry on', 1), second]);
  // a resumed session repeats the first compaction; one was prepared ahead; one belongs to a sub-agent
  write(join(two, 'b.jsonl'), [
    { ...first, uuid: id(), sessionId: 'resumed' },
    marker('x', [], 4, 3, { precomputed: true }),
    { ...marker('x', [], 999_000, 4), isSidechain: true },
  ]);
  const j = run(['waits', '--json'], { config });
  assert.equal(j.code, 0, j.err);
  const w = JSON.parse(j.out) as Record<string, number>;
  assert.equal(w.compactions, 2);
  assert.equal(w.waitedMs, 300_000);
  assert.equal(w.longestMs, 200_000);
  assert.equal(w.preparedAhead, 1);
  assert.equal(w.sessionFiles, 2);

  const t = run(['waits'], { config });
  assert.equal(t.code, 0, t.err);
  assert.ok(t.out.startsWith('Claude Code compacted your chats 2 times on this machine. You waited 5 min 0 s for it.\n'));
  assert.ok(t.out.includes('The longest took 3 min 20 s.'));
  assert.ok(t.out.includes('(1 more was prepared ahead of time and is not counted.)'));
  assert.ok(t.out.includes('Nothing left this machine.'));

  const none = run(['waits'], { config: join(scratch(), 'empty') });
  assert.equal(none.code, 0);
  assert.match(none.out, /^No Claude Code sessions found in /);
});

// ---------- recall ----------

test('recall reads back a ref from the digest and searches what was cut', () => {
  const dir = scratch();
  const file = join(dir, 'chat.json');
  writeFileSync(file, JSON.stringify(anthropicChat(30)));
  const ref = run(['recall', file, 't2']);
  assert.equal(ref.code, 0, ref.err);
  assert.ok(ref.out.includes('Request 2: please make handler_2'));
  const found = run(['recall', file, '--query', 'secret-marker-10']);
  assert.equal(found.code, 0, found.err);
  assert.ok(found.out.includes('secret-marker-10'));
  assert.equal(run(['recall', file, 'secret-marker-10']).out, found.out, 'words after the file are a search');
  assert.ok(run(['recall', file, 't2', '--chars', '300']).out.length < ref.out.length);
});

// ---------- when something is wrong ----------

test('the command says what is wrong in plain words', () => {
  const missing = run([join(scratch(), 'nope.json')]);
  assert.equal(missing.code, 1);
  assert.match(missing.err, /^There is no file at .*nope\.json\.\n$/);

  const flag = run(['--bogus']);
  assert.equal(flag.code, 2);
  assert.match(flag.err, /^Unknown option --bogus\./);

  const budget = run(['x.json', '--budget', 'lots']);
  assert.equal(budget.code, 2);
  assert.match(budget.err, /--budget needs a number above zero/);

  const empty = run(['-'], { input: '' });
  assert.equal(empty.code, 1);
  assert.equal(empty.err, 'No messages found in the input.\n');

  // The bare command says how it is used. It never reads standard input unasked:
  // a shell run by a program can hold that open with nothing coming, and the command would hang.
  const bare = run([], { input: JSON.stringify(anthropicChat(30)) });
  assert.equal(bare.code, 0);
  assert.ok(bare.out.includes('npx foldback --last') && !bare.out.includes('<foldback'), 'the bare command prints the help');
  const bareBudget = run(['--budget', '3000'], { input: JSON.stringify(anthropicChat(30)) });
  assert.ok(bareBudget.out.includes('npx foldback --last') && !bareBudget.out.includes('<foldback'));

  const noRef = run(['recall', join(scratch(), 'x.json')]);
  assert.equal(noRef.code, 1, 'the file is checked first');
  const help = run(['--help']);
  assert.equal(help.code, 0);
  assert.ok(help.out.includes('npx foldback --last') && help.out.includes('Nothing is sent anywhere.'));
  assert.match(run(['--version']).out, /^\d+\.\d+\.\d+\n$/);
});

// ---------- the line readers ----------

test('lines are read whole across the chunks a big file is read in', () => {
  const dir = scratch();
  const file = join(dir, 'big.jsonl');
  const filler = JSON.stringify({ type: 'filler', text: 'x'.repeat(980) });
  const needle = (n: number): string => JSON.stringify({ type: 'system', subtype: 'compact_boundary', n, pad: 'y'.repeat(2000) });
  const chunk = 1 << 23;
  const lines: string[] = [];
  let bytes = 0;
  const add = (l: string): void => {
    lines.push(l);
    bytes += l.length + 1;
  };
  while (bytes + filler.length + 1 < chunk - 400) add(filler);
  assert.ok(bytes < chunk && bytes + needle(1).length > chunk, 'the first marked line straddles the end of the first chunk');
  add(needle(1));
  for (let i = 0; i < 300; i++) add(filler);
  add(needle(2));
  writeFileSync(file, lines.join('\n') + '\n' + needle(3)); // the last line has no line break after it

  let all = 0;
  const read = eachLine(file, (line) => {
    assert.equal(line.toString('utf8'), lines[all] ?? needle(3));
    all++;
  });
  assert.equal(all, lines.length + 1);
  assert.equal(read, bytes + needle(3).length);

  const hits: number[] = [];
  eachLineWith(file, Buffer.from('"compact_boundary"'), (line) => {
    hits.push((JSON.parse(line.toString('utf8')) as { n: number }).n);
  });
  assert.deepEqual(hits, [1, 2, 3]);

  const firstOnly: number[] = [];
  eachLineWith(file, Buffer.from('"compact_boundary"'), (line) => {
    firstOnly.push((JSON.parse(line.toString('utf8')) as { n: number }).n);
    return false;
  });
  assert.deepEqual(firstOnly, [1]);
});
