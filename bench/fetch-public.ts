/**
 * Downloads the public Claude Code transcripts the benchmark can be rerun on:
 * four session files (about 21 MB) from the MIT-licensed dataset
 * crispwisp/wisp-claude-code-sessions on Hugging Face. They record five
 * compactions, one of which is continued in two files, which makes six cases.
 * Files already on disk are not fetched again.
 *
 *   node .build/bench/fetch-public.js [target folder]
 */
import { existsSync, mkdirSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const BASE = 'https://huggingface.co/datasets/crispwisp/wisp-claude-code-sessions/resolve/main/transcripts/-home-me/';
const FILES: [string, number][] = [
  ['0a3c90e0-cd2d-41f9-80e2-f6de188257ae.jsonl', 14594455],
  ['df04f351-9677-4723-b621-7fb5a597caba.jsonl', 4917220],
  ['2264fc52-a01a-4aa9-9212-98cf2eaf09cd.jsonl', 1527689],
  ['da701882-12d5-433d-a358-35710a73711e.jsonl', 530007],
];

const target = join(process.argv[2] ?? join('bench', 'data', 'public'), '-home-me');
mkdirSync(target, { recursive: true });
for (const [name, size] of FILES) {
  const path = join(target, name);
  if (existsSync(path) && statSync(path).size === size) {
    console.log(`have   ${name}`);
    continue;
  }
  const res = await fetch(BASE + name);
  if (!res.ok) throw new Error(`${name}: HTTP ${res.status}`);
  const bytes = Buffer.from(await res.arrayBuffer());
  if (bytes.length !== size) throw new Error(`${name}: expected ${size} bytes, got ${bytes.length}`);
  writeFileSync(path, bytes);
  console.log(`saved  ${name} (${(size / 1e6).toFixed(1)} MB)`);
}
