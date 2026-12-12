/**
 * Anchors are the concrete names a conversation hangs on: file paths, code
 * identifiers, URLs. They are found by pattern, with no model.
 */

const WORD = /[A-Za-z_$][A-Za-z0-9_$]{3,}/g;

/**
 * True for tokens that look like code rather than prose: snake_case,
 * camelCase, PascalCase with two humps, SCREAMING_SNAKE.
 */
export function isCodeLike(w: string): boolean {
  if (w.length < 5 || w.length > 64) return false;
  let lower = 0;
  let upper = 0;
  let inner = false; // an underscore or $ with characters on both sides
  let hump = false; // lower-case letter or digit directly followed by upper-case
  for (let i = 0; i < w.length; i++) {
    const c = w.charCodeAt(i);
    if (c >= 97 && c <= 122) lower++;
    else if (c >= 65 && c <= 90) {
      upper++;
      if (i > 0) {
        const p = w.charCodeAt(i - 1);
        if ((p >= 97 && p <= 122) || (p >= 48 && p <= 57)) hump = true;
      }
    } else if ((c === 95 || c === 36) && i > 0 && i < w.length - 1) inner = true;
  }
  if (inner) return lower + upper >= 3;
  return hump && lower >= 2;
}

/** Code-like identifiers in a text, in order of first appearance, without repeats. */
export function identifiers(text: string, into: Set<string> = new Set()): Set<string> {
  WORD.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = WORD.exec(text)) !== null) {
    const w = m[0];
    if (isCodeLike(w)) into.add(w);
  }
  return into;
}

const URL_RE = /https?:\/\/[^\s"'`<>)\]}\\,]+/g;

/** A URL reduced to host and path: no scheme, no query, no trailing punctuation. '' when it is not a real address. */
export function urlKey(raw: string): string {
  let u = raw.replace(/^https?:\/\//, '');
  const q = u.search(/[?#]/);
  if (q !== -1) u = u.slice(0, q);
  u = u.replace(/[.,;:!?'"/]+$/, '');
  if (u.length < 4 || u.indexOf('.') === -1) return '';
  return u.length > 120 ? u.slice(0, 120) : u;
}

/** URLs as they were written, in order of appearance. */
export function rawUrls(text: string): string[] {
  if (text.indexOf('://') === -1) return [];
  const out: string[] = [];
  URL_RE.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = URL_RE.exec(text)) !== null) out.push(m[0].replace(/[.,;:!?'"]+$/, ''));
  return out;
}

/** URLs reduced to host and path, in order of first appearance, without repeats. */
export function urls(text: string, into: Set<string> = new Set()): Set<string> {
  for (const raw of rawUrls(text)) {
    const k = urlKey(raw);
    if (k.length > 0) into.add(k);
  }
  return into;
}

const PATH_RE = /(?:[A-Za-z]:)?(?:~|\.{1,2})?(?:\/[\w@.+\-()[\]]+)+|[\w@.+\-]+(?:\/[\w@.+\-()[\]]+)+/g;
const BARE_FILE_RE =
  /(?<![\w/.\-])[\w\-]+(?:\.[\w\-]+)*\.(?:tsx?|jsx?|mjs|cjs|py|rb|go|rs|java|kt|swift|php|cs|cpp|cc|hpp|h|c|sql|sh|bash|zsh|md|mdx|json|jsonl|ya?ml|toml|ini|env|lock|css|scss|html?|vue|svelte|ipynb|csv|tsv|txt|xml|proto|graphql|tf|gradle|plist)(?![\w])/g;
const EXT_RE = /\.[A-Za-z0-9]{1,8}$/;

function cleanPath(p: string): string {
  let s = p.replace(/[.,;:!?)\]]+$/, '');
  const colon = s.search(/:\d/);
  if (colon > 1) s = s.slice(0, colon);
  return s;
}

/** True when a slash-separated token is a file path rather than `and/or` or a date. */
function plausiblePath(p: string): boolean {
  if (p.length < 4 || p.length > 300) return false;
  const lastSlash = p.lastIndexOf('/');
  const last = p.slice(lastSlash + 1);
  if (EXT_RE.test(last) && /[A-Za-z]/.test(last)) return true;
  const c = p.charCodeAt(0);
  // rooted or explicitly relative, with at least two segments
  if (c === 47 || c === 126 || c === 46) return p.indexOf('/', 1) !== -1 && /[A-Za-z]/.test(p);
  return false;
}

/** File paths in a text, in order of first appearance, without repeats. */
export function paths(text: string, into: Set<string> = new Set()): Set<string> {
  if (text.indexOf('/') !== -1) {
    PATH_RE.lastIndex = 0;
    let m: RegExpExecArray | null;
    while ((m = PATH_RE.exec(text)) !== null) {
      // skip the host/path part of a URL
      const before = m.index >= 3 ? text.slice(m.index - 3, m.index) : '';
      if (before.endsWith(':/') || before.endsWith('://') || text.charCodeAt(m.index - 1) === 58) {
        continue;
      }
      const p = cleanPath(m[0]);
      if (plausiblePath(p)) into.add(p);
    }
  }
  return into;
}

/** File names with a known extension that appear without a directory. */
export function bareFiles(text: string, into: Set<string> = new Set()): Set<string> {
  if (text.indexOf('.') === -1) return into;
  BARE_FILE_RE.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = BARE_FILE_RE.exec(text)) !== null) into.add(m[0]);
  return into;
}

/** Last path segment. */
export function basename(p: string): string {
  const s = p.endsWith('/') ? p.slice(0, -1) : p;
  const i = s.lastIndexOf('/');
  return i === -1 ? s : s.slice(i + 1);
}

/** Directory part of a path, with the trailing slash, or '' when there is none. */
export function dirname(p: string): string {
  const i = p.lastIndexOf('/');
  return i === -1 ? '' : p.slice(0, i + 1);
}

/**
 * Every anchor in a text as a tagged key, for comparing two texts:
 * `p:dir/file.ts` (a path, by its last two segments), `f:file.ts` (a file
 * name), `i:identifier`, `u:host/path`.
 */
export function anchorKeys(text: string, into: Set<string> = new Set()): Set<string> {
  for (const p of paths(text)) {
    const parts = p.split('/').filter((s) => s.length > 0 && s !== '.' && s !== '..' && s !== '~');
    if (parts.length >= 2) into.add('p:' + parts[parts.length - 2] + '/' + parts[parts.length - 1]);
    const last = parts[parts.length - 1];
    if (last !== undefined && EXT_RE.test(last)) into.add('f:' + last);
  }
  for (const f of bareFiles(text)) into.add('f:' + f);
  for (const i of identifiers(text)) into.add('i:' + i);
  for (const u of urls(text)) into.add('u:' + u);
  return into;
}
