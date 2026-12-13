import assert from 'node:assert/strict';
import { test } from 'node:test';
import { compact } from '../src/index.js';
import { errorLine } from '../src/ledger.js';
import { changeGist, todoGist } from '../src/lines.js';

type Obj = Record<string, unknown>;

const PYTEST_FAIL = `FF..                                                                     [100%]
=================================== FAILURES ===================================
_____________________________ test_export_columns ______________________________

    def test_export_columns(client):
>       resp = client.get("/export.csv")
E       NameError: name 'joinedload' is not defined

app/routes/export.py:17: NameError
2 failed, 2 passed in 0.52s`;

test('a failed test run is told by its error, not by the banner above it', () => {
  assert.equal(errorLine(PYTEST_FAIL), "E NameError: name 'joinedload' is not defined");
  // with nothing under it, the banner is still better than nothing
  assert.equal(errorLine('========== 2 failed in 0.10s =========='), '========== 2 failed in 0.10s ==========');
});

test('a new line too long for its room is cut, not dropped', () => {
  const long = `from flask import Blueprint, Response, stream_with_context, ${'abort, '.repeat(10)}request`;
  const gist = changeGist({ old_string: 'from flask import Blueprint, Response', new_string: long }, 60);
  assert.ok(gist.startsWith('from flask import Blueprint, Response, stream_with'), gist);
  assert.ok(gist.endsWith('…') && gist.length <= 60, gist);
});

test('a todo list reads as the step under way and how far along it is', () => {
  assert.equal(todoGist('[x] Find the code\n[>] Fix it\n[ ] Test it'), '[>] Fix it (1/3 done)');
  assert.equal(todoGist('[x] Find the code\n[x] Fix it'), 'all 2 done');
  assert.equal(todoGist('[x] Find the code\n[ ] Fix it'), '1/2 done, next: [ ] Fix it');
});

test('a todo tool is shown as its list, never as an empty write, and its status words are not names', () => {
  const steps = ['Find the parser', 'Fix the crash', 'Run the tests'];
  const todos = (doing: number): Obj => ({
    todos: steps.map((content, i) => ({ content, status: i < doing ? 'completed' : i === doing ? 'in_progress' : 'pending' })),
  });
  const msgs: Obj[] = [{ role: 'user', content: 'Fix the crash in parse_header and keep the tests green.' }];
  let id = 0;
  const call = (name: string, input: Obj, result: string): void => {
    id++;
    msgs.push({ role: 'assistant', content: [{ type: 'tool_use', id: `tu_${id}`, name, input }] });
    msgs.push({ role: 'user', content: [{ type: 'tool_result', tool_use_id: `tu_${id}`, content: result }] });
  };
  const saved = 'Todos have been modified successfully. Ensure that you continue to use the todo list to track your progress.';
  for (let i = 0; i < 3; i++) {
    call('TodoWrite', todos(i), saved);
    for (let j = 0; j < 8; j++) {
      call('Read', { file_path: `/repo/src/parser_${i}_${j}.py` }, Array.from({ length: 40 }, (_, k) => `    value_${k} = step(${i}, ${j}, ${k})`).join('\n'));
    }
  }
  call('TodoWrite', todos(3), saved);
  msgs.push({ role: 'assistant', content: [{ type: 'text', text: 'Fixed: parse_header now checks for a missing header, and the tests pass.' }] });
  msgs.push({ role: 'user', content: 'Thanks. Now add a test for an empty header.' });
  msgs.push({ role: 'assistant', content: [{ type: 'text', text: 'Adding it now.' }] });

  const { digest } = compact(msgs, { budget: 1500, force: true });
  assert.doesNotMatch(digest, /^\s*> write\s*$/m, digest);
  assert.match(digest, /> TodoWrite \[>\] Fix the crash \(1\/3 done\)/, digest);
  assert.doesNotMatch(digest, /in_progress/, digest);
});
