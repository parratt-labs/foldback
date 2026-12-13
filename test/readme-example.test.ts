import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { compact } from '../src/index.js';

// the tests run from .build/test, two folders below the repository
const read = (path: string): string => readFileSync(new URL(`../../${path}`, import.meta.url), 'utf8');

/** The budget the README says the example was compacted with. */
const BUDGET = 1700;

test('the README shows the digest this version makes of docs/example-chat.json', () => {
  const chat = JSON.parse(read('docs/example-chat.json')) as unknown[];
  assert.equal(chat.length, 38, 'the README says the example chat has 38 messages');
  const { digest, stats } = compact(chat, { budget: BUDGET });
  assert.equal(stats.compacted, true);

  const readme = read('README.md');
  assert.ok(readme.includes(`\`budget: ${BUDGET}\``), `the README should say the example used budget: ${BUDGET}`);
  const block = /<!-- example digest[^>]*-->\s*```text\n([\s\S]*?)\n```/.exec(readme);
  assert.ok(block !== null, 'the README has no example digest');
  assert.equal(block[1], digest, 'the example digest in the README is out of date: paste in the digest this test expects');

  // what the example is there to show
  for (const part of ['Timeline', 'Files', 'Commands', 'Web', 'Errors', 'State', 'Names', 'Latest work']) {
    assert.ok(digest.includes(`\n## ${part}\n`), `the example digest has no ${part} part`);
  }
  // a change the latest work shows is not repeated in the timeline
  const latest = digest.slice(digest.indexOf('## Latest work'));
  const timeline = digest.slice(0, digest.indexOf('## Files'));
  for (const l of latest.split('\n').filter((x) => x.startsWith('  edit ') || x.startsWith('  write '))) {
    assert.ok(!timeline.includes(l.trim().slice(0, 60)), `shown twice: ${l}`);
  }
});
