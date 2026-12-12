/**
 * Saving the archive between requests, for code that keeps only the compacted
 * messages from `compact`. With `fold` and the framework adapters there is
 * nothing to save: they rebuild the archive from the history the framework
 * already keeps.
 *
 * Plain JSON would turn the bytes of an image or file (a Uint8Array, as the
 * Vercel AI SDK holds them) into an object of numbered keys. These keep them
 * as bytes.
 */
import { isObj } from './normalize.js';
import type { Archive, Format } from './types.js';

const FORMATS: readonly Format[] = ['anthropic', 'openai', 'responses', 'ai-sdk'];
const TAG = '$foldback';
// btoa and atob exist in Node 16+, browsers and edge runtimes.
const g = globalThis as unknown as { btoa(s: string): string; atob(s: string): string };

function toBase64(bytes: Uint8Array): string {
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) {
    s += String.fromCharCode.apply(null, Array.from(bytes.subarray(i, i + 0x8000)));
  }
  return g.btoa(s);
}

function fromBase64(text: string): Uint8Array {
  const s = g.atob(text);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

/** The archive as a string to store anywhere: a database row, a file, a cookie-free session. */
export function saveArchive(archive: Archive): string {
  return JSON.stringify(archive, function (this: Record<string, unknown>, key: string, value: unknown) {
    const raw = this[key];
    if (raw instanceof Uint8Array) return { [TAG]: 'bytes', base64: toBase64(raw) };
    if (raw instanceof ArrayBuffer) return { [TAG]: 'buffer', base64: toBase64(new Uint8Array(raw)) };
    return value;
  });
}

/** An archive back from the string `saveArchive` made. */
export function loadArchive(text: string): Archive {
  const parsed: unknown = JSON.parse(text, (_key, value: unknown) => {
    if (isObj(value) && typeof value[TAG] === 'string' && typeof value.base64 === 'string') {
      const bytes = fromBase64(value.base64);
      return value[TAG] === 'buffer' ? bytes.buffer : bytes;
    }
    return value;
  });
  if (!isObj(parsed) || parsed.v !== 1 || !Array.isArray(parsed.messages) || !FORMATS.includes(parsed.format as Format)) {
    throw new Error('foldback: not a saved archive');
  }
  return { v: 1, format: parsed.format as Format, messages: parsed.messages };
}
