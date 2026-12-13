import assert from 'node:assert/strict';
import { test } from 'node:test';
import { compact } from '../src/index.js';
import { shellEffect } from '../src/ledger.js';
import { scriptGist } from '../src/lines.js';
import { statedExit, unwrapResult } from '../src/normalize.js';

type Obj = Record<string, unknown>;

const filler = (seed: number, lines: number): string => {
  const out: string[] = [];
  for (let i = 0; i < lines; i++) out.push(`    value_${seed}_${i} = compute_step(${seed}, ${i})  # line ${i} of module ${seed}`);
  return out.join('\n');
};
/** A tool result the way a shell harness wraps it: the exit code, then the output. */
const wrapped = (code: number, output: string): string => `<returncode>${code}</returncode>\n<output>\n${output}\n</output>`;
const OK = wrapped(0, '');

/** One request worked on through a shell only: many lookups, then the steps given. */
function shellChat(steps: readonly (readonly [command: string, output: string])[], looks = 30): Obj[] {
  const msgs: Obj[] = [
    { role: 'system', content: 'You are a coding agent.' },
    { role: 'user', content: 'Fix the crash in parse_header and keep the tests green.' },
  ];
  let id = 0;
  const call = (command: string, output: string): void => {
    id++;
    msgs.push({ role: 'assistant', content: [{ type: 'tool_use', id: `tu_${id}`, name: 'bash', input: { command } }] });
    msgs.push({ role: 'user', content: [{ type: 'tool_result', tool_use_id: `tu_${id}`, content: output }] });
  };
  for (let i = 0; i < looks; i++) call(`cd /repo && sed -n '${i * 40 + 1},${i * 40 + 40}p' src/parser_${i}.py`, wrapped(0, filler(i, 40)));
  for (const [command, output] of steps) call(command, output);
  return msgs;
}

const EDIT = `cd /repo && sed -i 's/if header:/if header is not None:/' src/parser.py`;
const TEST = 'cd /repo && python -m pytest tests/test_parser.py -q 2>&1 | tail -5';
const OPTS = { budget: 1500, recallToolName: false } as const;

/** One part of the digest, from its heading to the next one. */
function part(digest: string, heading: string): string {
  const at = digest.indexOf(`## ${heading}\n`);
  assert.ok(at !== -1, `the digest has no "${heading}" part`);
  const end = digest.indexOf('\n## ', at + 1);
  return digest.slice(at, end === -1 ? digest.length : end);
}
/** The part of the digest that says where the latest request stands. */
const latestWork = (digest: string): string => part(digest, 'Latest work');

test('the digest says what the latest request changed and what was run after it', () => {
  const chat = shellChat([
    [EDIT, OK],
    [TEST, wrapped(0, '....\n4 passed in 0.12s')],
    ['cd /repo && git status --short', wrapped(0, ' M src/parser.py')],
  ]);
  const r = compact(chat, OPTS);
  assert.equal(r.stats.compacted, true);
  const work = latestWork(r.digest);
  assert.ok(work.includes(`sed -i 's/if header:/if header is not None:/' src/parser.py`), work);
  assert.ok(work.includes('python -m pytest tests/test_parser.py'), work);
  assert.ok(work.includes('4 passed in 0.12s'), work);
  // a lookup is neither a change nor a run
  assert.ok(!work.includes('git status'), work);
});

test('a change made through the shell counts as an edit of the file', () => {
  // lookups after the change, so the change is in the part the digest covers
  const after = Array.from({ length: 8 }, (_, i) => [`cd /repo && sed -n '1,40p' tests/test_${i}.py`, wrapped(0, filler(100 + i, 40))] as const);
  const r = compact(shellChat([[EDIT, OK], ...after]), OPTS);
  const files = part(r.digest, 'Files');
  const line = files.split('\n').find((l) => l.startsWith('src/parser.py '));
  assert.ok(line !== undefined, files);
  assert.match(line, /^src\/parser\.py \S*e/, line);
  // and the change is still listed, though lookups came after it
  assert.ok(latestWork(r.digest).includes('if header is not None'), r.digest);
});

test('a change that was put back is left out', () => {
  const chat = shellChat([
    [`cd /repo && sed -i 's/retries = 3/retries = 5/' src/client.py`, OK],
    ['cd /repo && git checkout -- src/client.py', OK],
    [EDIT, OK],
  ]);
  const work = latestWork(compact(chat, OPTS).digest);
  assert.ok(work.includes('if header is not None'), work);
  assert.ok(!work.includes('retries = 5'), work);
  assert.ok(work.includes('put back'), work);
});

test('setting the changes aside and putting them back in one command changes nothing', () => {
  const chat = shellChat([
    [EDIT, OK],
    ['cd /repo && git stash && python -m pytest tests/test_parser.py -q 2>&1 | tail -3 && git stash pop', wrapped(0, '1 failed, 3 passed in 0.20s\nDropped refs/stash@{0}')],
  ]);
  const work = latestWork(compact(chat, OPTS).digest);
  assert.ok(work.includes('if header is not None'), work);
  assert.ok(!work.includes('put back'), work);
});

test('a result that opens with a non-zero exit code is a failure', () => {
  assert.equal(statedExit(wrapped(1, 'boom')), 1);
  assert.equal(statedExit(wrapped(0, 'fine')), 0);
  assert.equal(statedExit('4 passed in 0.12s'), undefined);
  assert.equal(unwrapResult(wrapped(1, 'boom')).trim(), 'boom');
  const chat = shellChat([
    [EDIT, OK],
    [TEST, wrapped(1, 'E   AssertionError: expected 3 headers, got 2\n1 failed, 3 passed in 0.31s')],
  ]);
  const work = latestWork(compact(chat, OPTS).digest);
  const run = work.split('\n').find((l) => l.includes('pytest'));
  assert.ok(run !== undefined && run.includes('✗'), work);
  assert.ok(work.includes('1 failed, 3 passed in 0.31s') || work.includes('AssertionError: expected 3 headers, got 2'), work);
  assert.ok(!work.includes('<returncode>'), work);
});

test('what a shell command changes is read from the command', () => {
  const ops = (cmd: string): string[] => shellEffect(cmd).changes.map((c) => `${c.op} ${c.path}`);
  assert.deepEqual(ops(`sed -i 's/a/b/' src/x.py`), ['edit src/x.py']);
  assert.deepEqual(ops(`cat > notes.txt <<'EOF'\nhello\nEOF`), ['write notes.txt']);
  assert.deepEqual(ops('git checkout -- src/x.py'), ['revert src/x.py']);
  assert.deepEqual(ops('python -m pytest -q > /tmp/out.txt'), ['capture /tmp/out.txt']);
  const script = shellEffect(`python3 - <<'EOF'\np = 'src/a.py'\ns = open(p).read()\ns = s.replace('x = 1', 'x = 2')\nopen(p, 'w').write(s)\nEOF`);
  assert.deepEqual(
    script.changes.map((c) => `${c.op} ${c.path}`),
    ['edit src/a.py'],
  );
  assert.ok(script.changes[0]!.code !== undefined && script.changes[0]!.code.includes(`s.replace('x = 1', 'x = 2')`));
  assert.equal(shellEffect('python -m pytest tests -q').ran, true);
  assert.equal(shellEffect('cat src/x.py | head -20').ran, false);
  assert.equal(shellEffect('grep -rn "parse_header" src').ran, false);
});

test('an edit script is shown as the lines it puts in', () => {
  const code = [
    'import re',
    "with open('src/a.py') as f:",
    '    content = f.read()',
    'old = """    def run(self):',
    '        return self.go()"""',
    'new = """    def run(self):',
    '        if self.closed:',
    '            raise ClosedError()',
    '        return self.go()"""',
    'content = content.replace(old, new)',
    "with open('src/a.py', 'w') as f:",
    '    f.write(content)',
  ].join('\n');
  const gist = scriptGist(code, 400);
  assert.ok(gist.includes('if self.closed:') && gist.includes('raise ClosedError()'), gist);
  assert.ok(!gist.includes('return self.go()'), gist);
  assert.equal(scriptGist('print("hello")', 400), '');
});

test('without a recall tool the output carries no refs to recall by', () => {
  const chat = shellChat([
    [EDIT, OK],
    ['cd /repo && git diff', wrapped(0, filler(99, 120))],
  ]);
  const r = compact(chat, OPTS);
  const text = JSON.stringify(r.messages);
  assert.ok(!/recall m\d/.test(text), 'a clipped message still points at recall');
  assert.ok(!/\[m\d+\.\d+\]/.test(r.digest), 'the digest still carries refs');
  const withTool = JSON.stringify(compact(chat, { budget: 1500 }).messages);
  assert.ok(/recall m\d/.test(withTool) || /\[m\d+\.\d+\]/.test(withTool), 'with a recall tool the refs stay');
});

test('the same history always gives the same latest work', () => {
  const chat = shellChat([
    [EDIT, OK],
    [TEST, wrapped(0, '4 passed in 0.12s')],
  ]);
  assert.equal(compact(chat, OPTS).digest, compact(chat, OPTS).digest);
});
