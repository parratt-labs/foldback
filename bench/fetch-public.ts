/**
 * Downloads the public Claude Code transcripts the benchmark can be rerun on,
 * from Hugging Face. Files already on disk are not fetched again.
 *
 *   node .build/bench/fetch-public.js              the tuning set  -> bench/data/public
 *   node .build/bench/fetch-public.js --set fresh  the verdict set -> bench/data/fresh
 *
 * Tuning set: four session files (about 21 MB) of crispwisp/wisp-claude-code-sessions
 * (MIT). They record five compactions. Everything in foldback that was tuned
 * with a model in the loop was tuned on these.
 *
 * Verdict set: five session files (about 56 MB) by three other authors, which
 * nothing was tuned on: armand0e/claude-fable-5-claude-code (MIT),
 * AlinCiocan/fable-5-claude-code-traces (CC BY 4.0) and
 * T0X1N/neurips26-claude-code-traces (MIT).
 */
import { existsSync, mkdirSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

interface Source {
  /** Folder under the target the files are saved in. */
  folder: string;
  base: string;
  files: [string, number][];
}

const SETS: Record<string, { target: string; sources: Source[] }> = {
  public: {
    target: join('bench', 'data', 'public'),
    sources: [
      {
        folder: '-home-me',
        base: 'https://huggingface.co/datasets/crispwisp/wisp-claude-code-sessions/resolve/main/transcripts/-home-me/',
        files: [
          ['0a3c90e0-cd2d-41f9-80e2-f6de188257ae.jsonl', 14594455],
          ['df04f351-9677-4723-b621-7fb5a597caba.jsonl', 4917220],
          ['2264fc52-a01a-4aa9-9212-98cf2eaf09cd.jsonl', 1527689],
          ['da701882-12d5-433d-a358-35710a73711e.jsonl', 530007],
        ],
      },
    ],
  },
  fresh: {
    target: join('bench', 'data', 'fresh'),
    sources: [
      {
        folder: 'armand0e',
        base: 'https://huggingface.co/datasets/armand0e/claude-fable-5-claude-code/resolve/main/',
        files: [
          ['f956721a-0af7-4bdc-8678-3a493d8fcd39.jsonl', 13761523],
          ['6ae0aeed-340e-4b4d-9d74-f905a74ca2fc.jsonl', 6508280],
        ],
      },
      {
        folder: 'alinciocan',
        base: 'https://huggingface.co/datasets/AlinCiocan/fable-5-claude-code-traces/resolve/main/',
        files: [
          ['f58f23f9-69bf-41d9-b52b-53a4c5b4b55b.jsonl', 12111039],
          ['d6160187-2670-4b55-abe8-37e71c67fcdb.jsonl', 9695441],
        ],
      },
      {
        folder: 't0x1n',
        base: 'https://huggingface.co/datasets/T0X1N/neurips26-claude-code-traces/resolve/main/raw/C--Dev-NeuripsXMLIntern/',
        files: [['b0a0ba13-4b03-4cf3-a2aa-c30ecc8f9025.jsonl', 14139094]],
      },
    ],
  },
};

const args = process.argv.slice(2);
const setAt = args.indexOf('--set');
const set = SETS[setAt !== -1 ? (args[setAt + 1] ?? '') : 'public'];
if (set === undefined) throw new Error(`unknown set: use one of ${Object.keys(SETS).join(', ')}`);
const custom = args.find((a, i) => !a.startsWith('--') && i !== setAt + 1);
for (const src of set.sources) {
  const dir = join(custom ?? set.target, src.folder);
  mkdirSync(dir, { recursive: true });
  for (const [name, size] of src.files) {
    const path = join(dir, name);
    if (existsSync(path) && statSync(path).size === size) {
      console.log(`have   ${src.folder}/${name}`);
      continue;
    }
    const res = await fetch(src.base + name);
    if (!res.ok) throw new Error(`${name}: HTTP ${res.status}`);
    const bytes = Buffer.from(await res.arrayBuffer());
    if (bytes.length !== size) throw new Error(`${name}: expected ${size} bytes, got ${bytes.length}`);
    writeFileSync(path, bytes);
    console.log(`saved  ${src.folder}/${name} (${(size / 1e6).toFixed(1)} MB)`);
  }
}
