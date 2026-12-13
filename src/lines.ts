/**
 * The conversation broken into the lines a digest is built from: what the
 * person typed, what the assistant concluded at the end of each request, its
 * working notes, and one line per tool call (what was run or changed, and the
 * telling line of what came back). Each line carries the plain measurements
 * the scorer reads. Nothing here understands the text; it only splits,
 * counts and matches patterns.
 */
import { checklistOf, errorLine, inputCommand, inputPaths, opOf } from './ledger.js';
import { statedExit, unwrapResult } from './normalize.js';
import type { CallInfo, Note, Turn } from './turns.js';

/** Who a line came from. Each group has its own weights. */
export type Group = 'ask' | 'reply' | 'note' | 'call';
export const GROUPS: readonly Group[] = ['ask', 'reply', 'note', 'call'];

/** The measurements taken of every line, in the order the weights are stored in. */
export const FEATURES = [
  'bias',
  // where the line sits in its message
  'first',
  'early',
  'last',
  'blockShort',
  'blockLong',
  // its shape
  'short',
  'long',
  'num',
  'path',
  'code',
  'hash',
  'quote',
  'label',
  'tag',
  'question',
  // a line that only introduces what follows (a heading, or it ends with a colon); a table row
  'intro',
  'table',
  // words that mark a reason, a state, a failure, a change, an instruction
  'why',
  'state',
  'error',
  'change',
  'rule',
  // how far back it is
  'age',
  'age2',
  'far',
  'turnsBack',
  'newest',
  'recent',
  'oldest',
  // how much work the turn held
  'busy',
  // how its words are used elsewhere in the conversation
  'fwd',
  'fwdUser',
  'back',
  'rare',
  // tool calls only
  'shell',
  'edit',
  'look',
  'failed',
  'out',
  'mutates',
  'described',
  // the same thing is done again later: the same lookup, the same command, another edit of the same file
  'reread',
  'rerun',
  'reedit',
  // text the assistant wrote inside a command (a commit message, a note sent somewhere)
  'said',
] as const;
export type Feature = (typeof FEATURES)[number];
const F = Object.fromEntries(FEATURES.map((name, i) => [name, i])) as Record<Feature, number>;

export interface Unit {
  /** Index of its turn in the list of turns, and the turn's number. */
  ti: number;
  turn: number;
  group: Group;
  /** Where it sits inside the turn: message, block, line. */
  msg: number;
  block: number;
  line: number;
  text: string;
  /** Characters the line takes in the digest, with its mark and line break. */
  cost: number;
  /** Feature values, in the order of FEATURES. */
  x: number[];
  /** Ids of its distinct informative words. */
  words: number[];
  /** True for the opening line of a request: shown whenever anything of its turn is shown. */
  head: boolean;
  /** True for the first line of a request typed while the assistant was working. */
  later: boolean;
}

export interface Lines {
  units: Unit[];
  /** For each turn, the index of its opening request line; -1 when the turn has none. */
  heads: number[];
  /** How much each word id counts when judging whether a line says something new. */
  wordWeight: number[];
}

/** Where paths and commands are shown relative to: the root of the files, and the folder most commands ran from. */
export interface Base {
  root: string;
  cwd: string;
}

/** Content further back than this many characters gets one-line treatment; further than `far`, none. */
export const REACH = { near: 600_000, far: 3_000_000 };

const STOP = new Set(
  (
    'the and for was were with that this from not are has have had will would can could should but then than its into out all any ' +
    'you your our their they them been being which when what where who how why did does done use used using via per also only just ' +
    'after before there here about over under more most some such each other one two get got make made let now see new'
  ).split(' '),
);
const WORD_RE = /[a-z0-9_]{3,}/g;

/** The distinct informative words of a text, lower-cased, in order. */
export function wordsOf(text: string, cap = 40): string[] {
  const out: string[] = [];
  const lower = text.toLowerCase();
  WORD_RE.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = WORD_RE.exec(lower)) !== null) {
    const w = m[0];
    if (STOP.has(w) || out.indexOf(w) !== -1) continue;
    out.push(w);
    if (out.length >= cap) break;
  }
  return out;
}

/** `mcp__server__do_thing` reads better as `do_thing`. */
export function shortTool(name: string): string {
  const i = name.lastIndexOf('__');
  return i !== -1 && i + 2 < name.length ? name.slice(i + 2) : name;
}

export function oneLine(text: string, max: number): string {
  const nl = text.indexOf('\n');
  const first = (nl === -1 ? text : text.slice(0, nl)).replace(/\s+/g, ' ').trim();
  const more = nl !== -1 && text.slice(nl).trim().length > 0;
  if (first.length > max) return first.slice(0, max - 1) + '…';
  return more ? first + ' …' : first;
}

/**
 * Drop a leading `cd <folder> &&` when the digest already names that folder
 * (the file root, or the folder most commands ran from). A folder under the
 * root is shown relative.
 */
export function stripCd(cmd: string, base: Base): string {
  if (base.root.length === 0 && base.cwd.length === 0) return cmd;
  const m = /^\s*cd\s+(?:"([^"]*)"|'([^']*)'|(\S+))\s*(?:&&|;)\s*/.exec(cmd);
  if (m === null) return cmd;
  const dir = m[1] ?? m[2] ?? m[3] ?? '';
  const d = dir.endsWith('/') ? dir : dir + '/';
  if (d === base.root || (base.cwd.length > 0 && d === base.cwd + '/')) return cmd.slice(m[0].length);
  if (base.root.length > 0 && d.startsWith(base.root)) return `cd ${d.slice(base.root.length, -1)} && ${cmd.slice(m[0].length)}`;
  return cmd;
}

export const relTo = (path: string, root: string): string =>
  root.length > 0 && path.startsWith(root) && path.length > root.length ? path.slice(root.length) : path;

const WRITTEN_KEY =
  /^(?:new_string|new_str|old_string|old_str|content|contents|file_text|insert_text|new_content|new_source|patch|diff|code|body|replacement)$/i;
const NEW_KEY = /^(?:new_string|new_str|content|contents|file_text|insert_text|new_content|new_source|replacement|code)$/i;
const OLD_KEY = /^(?:old_string|old_str)$/i;
const NOTE_KEY = /^(?:description|explanation|reason|summary|title)$/i;

/** The short string arguments of a tool call that are not file paths or text being written. */
function argGist(input: unknown, skip: readonly string[], max: number): string {
  const parts: string[] = [];
  const add = (x: string): void => {
    if (x.length === 0 || skip.indexOf(x) !== -1) return;
    parts.push(oneLine(x, 90));
  };
  const walk = (v: unknown, depth: number): void => {
    if (typeof v !== 'object' || v === null) return;
    if (Array.isArray(v)) {
      for (const x of v) {
        if (typeof x === 'string') add(x);
        else if (depth < 2) walk(x, depth + 1);
      }
      return;
    }
    const o = v as Record<string, unknown>;
    for (const k of Object.keys(o)) {
      const x = o[k];
      if (typeof x === 'string') {
        if (!WRITTEN_KEY.test(k)) add(x);
      } else if (depth < 2) walk(x, depth + 1);
    }
  };
  if (typeof input === 'string') add(input);
  else walk(input, 0);
  const text = parts.join(' · ');
  return text.length > max ? text.slice(0, max - 1) + '…' : text;
}

const FENCE = /^\s*(?:```|~~~)/;
const RULE_LINE = /^[\s|:+-]*$|^\s*(?:[-=*_]\s*){3,}$/;
const LEAD_MARK = /^(?:(?:[-*+•–]|\d{1,3}[.)]|#{1,6}|>)\s+)+/;
const SENTENCE = /(?<=[.!?])\s+(?=[A-Z0-9"'`([*_])/;

interface Piece {
  text: string;
  /** The line opened with a label such as `Root cause:` or was a heading. */
  label: boolean;
  /** The line only introduces what follows: a heading, or it ends with a colon. */
  intro: boolean;
}

/** Longest line kept whole; a longer one is split at sentence ends, then cut. */
const LINE_CAP = 300;
/** Characters of one message that are read at all: its opening and its end. */
const TEXT_HEAD = 40_000;
const TEXT_TAIL = 20_000;

/** A text as the lines it is made of: list marks and headings stripped, long paragraphs split at sentence ends. */
export function piecesOf(text: string): Piece[] {
  const src = text.length > TEXT_HEAD + TEXT_TAIL ? text.slice(0, TEXT_HEAD) + '\n' + text.slice(text.length - TEXT_TAIL) : text;
  const out: Piece[] = [];
  let fence = false;
  let prev = '';
  const push = (t: string, label: boolean, heading = false): void => {
    const s = t.length > LINE_CAP ? t.slice(0, LINE_CAP - 1) + '…' : t;
    if (s.length < 2 || s === prev) return;
    prev = s;
    out.push({ text: s, label, intro: heading || s.endsWith(':') });
  };
  let start = 0;
  while (start <= src.length) {
    let end = src.indexOf('\n', start);
    if (end === -1) end = src.length;
    const raw = src.slice(start, end);
    start = end + 1;
    if (FENCE.test(raw)) {
      fence = !fence;
      continue;
    }
    let line = raw.replace(/\s+/g, ' ').trim();
    if (line.length === 0 || RULE_LINE.test(line)) continue;
    if (fence) {
      push(line, false);
      continue;
    }
    const heading = line.charCodeAt(0) === 35;
    line = line.replace(LEAD_MARK, '');
    const bold = line.startsWith('**');
    if (line.indexOf('**') !== -1) line = line.replace(/\*\*/g, '');
    const label = heading || bold || /^[A-Z][\w /&()'-]{1,40}:(?:\s|$)/.test(line);
    if (line.length <= LINE_CAP) push(line, label, heading);
    else {
      const parts = line.split(SENTENCE);
      for (let i = 0; i < parts.length; i++) push(parts[i]!.trim(), label && i === 0, heading);
    }
  }
  return out;
}

const HAS_NUM = /\d/;
const HAS_PATH = /(?:^|[\s"'`(=:])(?:~|\.{1,2})?\/[\w@.+-]+(?:\/[\w@.+-]+)+|[\w-]+\.(?:tsx?|jsx?|mjs|cjs|py|rb|go|rs|java|kt|swift|php|cs|cpp|cc|hpp|h|c|sql|sh|md|json|jsonl|ya?ml|toml|ini|env|lock|css|scss|html?|vue|svelte|csv|txt|xml|conf|cfg|log)\b/;
const HAS_CODE = /`[^`\n]{2,}`|\b[a-z]+[A-Z][A-Za-z0-9]*\b|\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b|\b[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*\b|--[a-z][\w-]+|\(\)/;
const HAS_HASH = /\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}\b/;
const HAS_QUOTE = /"[^"\n]{3,}"|“[^”\n]{3,}”|(?:^|\s)'[^'\n]{3,}'/;
const TAG_LINE = /^<\/?[A-Za-z][^>]*>$|^<[A-Za-z][\w-]*(?:\s[^>]*)?>\s*$/;
const CUE_WHY =
  /\b(?:because|since|so that|therefore|root cause|caused by|turns? out|turned out|the (?:problem|issue|bug|reason|cause|culprit|fix|catch) (?:is|was)|due to|instead of|rather than|decided|chose|chosen|going with|went with|opted|trade-?off|which means|that'?s why|otherwise|so (?:i|we|it))\b/i;
const CUE_STATE =
  /\b(?:done|finished|complete[ds]?|remaining|remains|next|todo|to do|pending|still|in progress|not yet|left to|waiting|blocked|ready|so far|status|currently|need(?:s)? (?:to|you)|verified|confirmed|works|working|passes|passing|green)\b/i;
const CUE_ERROR =
  /\b(?:errors?|fail(?:s|ed|ing|ure)?|broken|bugs?|crash(?:es|ed)?|exception|wrong|doesn'?t work|not working|rejected|denied|timed? ?out|missing|invalid|regression|conflict|hangs?|stuck)\b/i;
const CUE_CHANGE =
  /\b(?:add(?:ed|s)?|remov(?:ed|es)|renam(?:ed|es)|chang(?:ed|es)|updat(?:ed|es)|creat(?:ed|es)|mov(?:ed|es)|replac(?:ed|es)|rewrote|rewritten|fix(?:ed|es)|set to|switched|merged|committed|pushed|deployed|installed|deleted|wired|implemented|refactored|bumped|now (?:uses|is|has|runs|reads|writes))\b/i;
const CUE_RULE =
  /\b(?:always|never|don'?t|do not|must|should(?:n'?t)?|only|make sure|ensure|prefer|from now on|no longer|stop|avoid|need(?:s)? to|want(?:s)?|please|important|remember|instead|not allowed|without|keep|let'?s|i'?d like|can you|could you)\b/i;

/** Commands that change something, as opposed to ones that only look. */
const MUTATES =
  /\b(?:git\s+(?:commit|push|merge|rebase|reset|revert|cherry-pick|tag|stash|mv|rm|add|pull|clone|init|checkout|switch|restore|worktree)|(?:npm|pnpm|yarn|bun)\s+(?:install|i|add|remove|uninstall|publish|ci|link|version|run\s+(?:build|deploy|migrate))|pip3?\s+(?:install|uninstall)|uv\s+(?:add|pip|sync)|cargo\s+(?:add|build|install|publish)|go\s+(?:build|install|get)|make\b|docker\s+(?:build|run|push|rm|stop|compose)|kubectl\s+(?:apply|delete|create|scale|rollout)|terraform\s+(?:apply|destroy)|systemctl\s+(?:start|stop|restart|enable|disable|reload)|brew\s+(?:install|uninstall|upgrade)|apt(?:-get)?\s+(?:install|remove|upgrade)|pacman\s+-S|gh\s+(?:pr|issue|release|repo)\s+(?:create|merge|close|comment|edit)|vercel|railway\s+up|supabase\s+(?:db|migration|functions)|rm|mv|cp|mkdir|chmod|chown|ln|touch|tee|kill|pkill|killall|sed\s+-i|curl\s+[^|]*-X\s*(?:POST|PUT|PATCH|DELETE)|psql\b[^|]*-c)\b|(?:^|[^>&\d])>{1,2}\s*[\w~./"'$]/;

/** Fill in the features that only depend on the line's own text. */
function shape(x: number[], text: string, label: boolean, intro = false): void {
  if (intro) x[F.intro] = 1;
  if (text.charCodeAt(0) === 124) x[F.table] = 1;
  if (text.length < 40) x[F.short] = 1;
  else if (text.length > 160) x[F.long] = 1;
  if (HAS_NUM.test(text)) x[F.num] = 1;
  if (HAS_PATH.test(text)) x[F.path] = 1;
  if (HAS_CODE.test(text)) x[F.code] = 1;
  if (HAS_HASH.test(text)) x[F.hash] = 1;
  if (HAS_QUOTE.test(text)) x[F.quote] = 1;
  if (label) x[F.label] = 1;
  if (TAG_LINE.test(text)) x[F.tag] = 1;
  if (text.endsWith('?')) x[F.question] = 1;
  if (CUE_WHY.test(text)) x[F.why] = 1;
  if (CUE_STATE.test(text)) x[F.state] = 1;
  if (CUE_ERROR.test(text)) x[F.error] = 1;
  if (CUE_CHANGE.test(text)) x[F.change] = 1;
  if (CUE_RULE.test(text)) x[F.rule] = 1;
}

const blank = (): number[] => {
  const x = new Array<number>(FEATURES.length).fill(0);
  x[F.bias] = 1;
  return x;
};

/** Lines of tool output that are looked at for the telling one: this many from the top, this many from the end. */
const OUT_HEAD = 60;
const OUT_TAIL = 40;
const TELLS = /\b(?:pass(?:ed|es|ing)?|fail(?:ed|s|ure|ures)?|errors?|warnings?|ok|done|success(?:ful|fully)?|total|built|compiled|created|updated|installed|removed|deleted|commit|tests?|files? changed|insertions?|up to date|already|skipped|found|matches?)\b/i;

/**
 * The telling line of what a tool call returned. A failure gives its error
 * line. Otherwise it is the line the assistant went on to talk about: the
 * model read the output, so what it repeated next marks what mattered. Failing
 * that, a closing line that reports an outcome. '' when nothing stands out.
 */
export function resultGist(c: CallInfo, after: ReadonlySet<string>, cap: number): string {
  if (c.rMsg === -1 || c.rText.length === 0) return '';
  if (c.error) {
    const l = errorLine(c.rText);
    if (l.length > 0) return oneLine(l, cap);
    const code = statedExit(c.rText);
    return code !== undefined ? `exit ${code}` : '';
  }
  const text = unwrapResult(c.rText);
  if (text.length === 0) return '';
  if (text.length <= 140) {
    const flat = text.replace(/\s*\n\s*/g, ' / ').replace(/\s+/g, ' ').trim();
    return flat.length > 0 && flat.length <= cap ? flat : '';
  }
  const lines: string[] = [];
  let start = 0;
  while (start < text.length && lines.length < OUT_HEAD) {
    let end = text.indexOf('\n', start);
    if (end === -1) end = text.length;
    if (end > start) lines.push(text.slice(start, Math.min(end, start + 400)));
    start = end + 1;
  }
  if (start < text.length) {
    const tail: string[] = [];
    let end = text.length;
    while (end > start && tail.length < OUT_TAIL) {
      let s = text.lastIndexOf('\n', end - 1);
      if (s < start) s = start - 1;
      if (end - s > 1) tail.push(text.slice(s + 1, Math.min(end, s + 401)));
      end = s;
    }
    for (let i = tail.length - 1; i >= 0; i--) lines.push(tail[i]!);
  }
  let best = '';
  let bestScore = 0;
  if (after.size > 0) {
    for (const raw of lines) {
      const l = raw.trim();
      if (l.length < 6) continue;
      let score = 0;
      for (const w of wordsOf(l, 24)) {
        if (after.has(w)) score += w.length >= 6 || HAS_NUM.test(w) ? 1 : 0.5;
      }
      if (score > bestScore) {
        bestScore = score;
        best = l;
      }
    }
  }
  if (bestScore >= 2) return oneLine(best, cap);
  for (let i = lines.length - 1; i >= Math.max(0, lines.length - 3); i--) {
    const l = lines[i]!.trim();
    if (l.length >= 4 && l.length <= cap && TELLS.test(l) && (HAS_NUM.test(l) || l.length < 60)) return l.replace(/\s+/g, ' ');
  }
  return '';
}

const DECOR = /^[=\-*_#~ ]{3,}|[=\-*_#~ ]{3,}$/g;

/**
 * How a run ended, for the list of what was run after the last change: the
 * error line of a failure, and the closing lines that report an outcome
 * (`Ran 115 tests`, `OK`, `1 skipped in 0.07s`).
 */
export function outcome(c: CallInfo, cap: number): string {
  if (c.rMsg === -1) return '';
  const whole = unwrapResult(c.rText).trim();
  let failed = '';
  if (c.error) {
    failed = errorLine(whole);
    if (failed.length === 0) {
      const code = statedExit(c.rText);
      failed = code !== undefined ? `exit ${code}` : 'failed';
    }
  }
  if (whole.length === 0) return failed;
  const flat = whole.replace(/\s*\n\s*/g, ' / ').replace(/\s+/g, ' ');
  if (flat.length <= cap) return flat;
  const text = whole.length > 6000 ? whole.slice(whole.length - 6000) : whole;
  const closing: string[] = [];
  for (const raw of text.split('\n').slice(-8)) {
    const l = raw.replace(DECOR, '').replace(/\s+/g, ' ').trim();
    if (l.length < 2 || l.length > cap || l === failed || /^(?:File "|at \S+ \(|Traceback\b)/.test(l)) continue;
    if (TELLS.test(l) && (HAS_NUM.test(l) || l.length < 12)) closing.push(l);
  }
  const parts = failed.length > 0 ? [failed, ...closing.slice(-1)] : closing.slice(-2);
  if (parts.length === 0) {
    const last = text.split('\n').pop() ?? '';
    return oneLine(last.replace(/\s+/g, ' ').trim(), cap);
  }
  const joined = parts.join(' / ');
  return joined.length <= cap ? joined : oneLine(parts[0]!, cap);
}

const TRIPLE = /\'\'\'|"""/;
/** A line that opens a text: `old = '…`, `new = """…`. */
const OPENS = /^[A-Za-z_]\w*\s*=\s*[rbfu]?['"]/;
const OPEN_QUOTE = /^(?:[A-Za-z_]\w*\s*=\s*)?[rbfu]?(?:\'\'\'|"""|'|")\\?/;
const CLOSE_QUOTE = /(?:\'\'\'|"""|'|")[),;]*$/;
/** A script line without what wraps a text: `new = """` in front, a closing quote behind. */
const coreOf = (l: string): string => l.replace(OPEN_QUOTE, '').replace(CLOSE_QUOTE, '').trim();

/**
 * The lines an edit script puts in. A script that swaps one text for another
 * gives the old text, then the new one: the lines it keeps are in both, the
 * lines it adds only in the new text. '' when the script has no such shape.
 */
export function scriptGist(code: string, cap: number): string {
  const src = code.length > 30_000 ? code.slice(0, 30_000) : code;
  // a text may be given on one line with its line breaks written out (\n)
  const raw: string[] = [];
  for (const line of src.split('\n')) for (const piece of line.split('\\n')) raw.push(piece.trim());
  const core = raw.map(coreOf);
  // the new text holds the lines that repeat earlier ones
  const met = new Set<string>();
  let from = -1;
  let to = -1;
  for (let i = 0; i < core.length; i++) {
    const l = core[i]!;
    if (l.length < 6) continue;
    if (met.has(l)) {
      if (from === -1) from = i;
      to = i;
    } else met.add(l);
  }
  if (from === -1) return '';
  // it opens where its string opens, and runs to where that string closes
  let start = from;
  for (let i = from; i >= Math.max(0, from - 60); i--) {
    if (TRIPLE.test(raw[i]!) || OPENS.test(raw[i]!)) {
      start = i;
      break;
    }
  }
  const closes = TRIPLE.test(raw[start]!) ? TRIPLE : CLOSE_QUOTE;
  let end = to;
  for (let i = Math.max(to, start + 1); i < Math.min(raw.length, to + 60); i++) {
    if (closes.test(raw[i]!)) {
      end = i;
      break;
    }
  }
  const before = new Set<string>();
  for (let i = 0; i < start; i++) before.add(core[i]!);
  const picked: string[] = [];
  let used = 0;
  let more = 0;
  for (let i = start; i <= end; i++) {
    if (before.has(core[i]!)) continue;
    const shown = i === start ? raw[i]!.replace(OPEN_QUOTE, '') : raw[i]!;
    const l = (i === end ? shown.replace(CLOSE_QUOTE, '') : shown).replace(/\\(["'])/g, '$1').trim();
    if (l.length < 3 || /^[{}()[\];,]+$/.test(l)) continue;
    const cost = l.length + (picked.length > 0 ? 3 : 0);
    if (used + cost > cap) {
      more++;
      continue;
    }
    picked.push(l);
    used += cost;
  }
  if (picked.length === 0) return '';
  return picked.join(' ⏎ ') + (more > 0 ? ` (+${more} lines)` : '');
}

const PLUMBING =
  /^(?:import\s|from\s+\S+\s+import\s|with\s+open\(|[\w.]+\s*=\s*open\(|[\w.]+\s*=\s*[\w.]+\.read(?:lines|_text)?\(\)|[\w.]+\.write(?:lines|_text)?\(|[\w.]+\.close\(\)|print\(|sys\.exit|exit\(|#)/;

/** An edit script without the lines that only open, read, write and report: what is left says what it changes. */
export function scriptBody(code: string): string {
  const out: string[] = [];
  for (const line of (code.length > 30_000 ? code.slice(0, 30_000) : code).split('\n')) {
    const l = line.replace(/\s+/g, ' ').trim();
    if (l.length > 0 && !PLUMBING.test(l)) out.push(l);
  }
  return out.join(' ⏎ ');
}

/** The first lines that an edit puts in and that were not there before. */
export function changeGist(input: unknown, cap: number): string {
  if (typeof input !== 'object' || input === null || Array.isArray(input)) return '';
  const o = input as Record<string, unknown>;
  let added = '';
  let old = '';
  for (const k of Object.keys(o)) {
    const v = o[k];
    if (typeof v !== 'string') continue;
    if (added.length === 0 && NEW_KEY.test(k)) added = v;
    else if (old.length === 0 && OLD_KEY.test(k)) old = v;
  }
  if (added.length === 0) return '';
  const before = new Set(old.length > 0 ? old.slice(0, 20_000).split('\n').map((l) => l.trim()) : []);
  const picked: string[] = [];
  let used = 0;
  let more = 0;
  let start = 0;
  let firstLeft = '';
  const src = added.length > 20_000 ? added.slice(0, 20_000) : added;
  while (start < src.length) {
    let end = src.indexOf('\n', start);
    if (end === -1) end = src.length;
    const l = src.slice(start, end).trim();
    start = end + 1;
    if (l.length < 3 || before.has(l) || /^[{}()[\];,]+$/.test(l)) continue;
    if (used + l.length + 3 > cap) {
      if (more === 0) firstLeft = l;
      more++;
      continue;
    }
    picked.push(l);
    used += l.length + 3;
  }
  if (picked.length === 0) {
    // no new line fits whole: the first one, cut to the room, rather than nothing
    const rest = more > 1 ? ` (+${more - 1} lines)` : '';
    const room = cap - rest.length - 1;
    return firstLeft.length === 0 || room < 20 ? '' : `${firstLeft.slice(0, room)}…${rest}`;
  }
  return picked.join(' ⏎ ') + (more > 0 ? ` (+${more} lines)` : '');
}

const HEREDOC = /<<-?\s*['"]?([A-Za-z_][A-Za-z0-9_]*)['"]?[^\n]*\n([\s\S]*?)\n\s*\1\b/g;
const LONG_QUOTE = /(?:-m|--message|--body|--title|--notes|-F\s+\w+=)\s*(?:"((?:[^"\\]|\\.){40,})"|'([^']{40,})')/g;

/** A line that reads as prose rather than as code or data. */
function isProse(l: string): boolean {
  if (l.length < 30) return false;
  let letters = 0;
  let spaces = 0;
  for (let i = 0; i < l.length; i++) {
    const c = l.charCodeAt(i);
    if ((c >= 97 && c <= 122) || (c >= 65 && c <= 90)) letters++;
    else if (c === 32) spaces++;
  }
  return spaces >= 4 && (letters + spaces) / l.length >= 0.8;
}

/** Prose the assistant wrote inside a shell command: a commit message, an issue body, a note sent to someone. */
function saidIn(command: string): string[] {
  if (command.length < 60) return [];
  const cmd = command.length > 12_000 ? command.slice(0, 12_000) : command;
  const texts: string[] = [];
  HEREDOC.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = HEREDOC.exec(cmd)) !== null) texts.push(m[2]!);
  LONG_QUOTE.lastIndex = 0;
  while ((m = LONG_QUOTE.exec(cmd)) !== null) texts.push((m[1] ?? m[2] ?? '').replace(/\\n/g, '\n').replace(/\\(["'`$])/g, '$1'));
  const out: string[] = [];
  for (const t of texts) for (const p of piecesOf(t)) if (isProse(p.text)) out.push(p.text);
  return out.slice(0, 24);
}

/** Characters the mark in front of a line under a request takes (`  > `). */
export const MARK_LEN = 4;
/** The opening line of a request is written `[t12] USER: …`. */
export const headCost = (turn: number, text: string): number => text.length + 10 + String(turn).length;

/** Longest a shown command, and what follows it, may be. */
const CMD_CAP = 180;
const GIST_CAP = 170;

interface CallLine {
  text: string;
  /** The ref of the result (` [m12.0]`), or '' when the result is short enough to need none. */
  ref: string;
  shell: boolean;
  edit: boolean;
  look: boolean;
  mutates: boolean;
  described: boolean;
  out: boolean;
  said: string[];
}

/** A todo list (one `[x]`, `[>]` or `[ ]` item a line) as the steps under way and the count done. */
export function todoGist(list: string): string {
  const items = list.split('\n');
  const done = items.filter((l) => l.startsWith('[x]')).length;
  const doing = items.filter((l) => l.startsWith('[>]'));
  if (doing.length > 0) return `${doing.join(' · ')} (${done}/${items.length} done)`;
  if (done === items.length) return `all ${items.length} done`;
  const next = items.find((l) => !l.startsWith('[x]'));
  return `${done}/${items.length} done, next: ${next}`;
}

/** One tool call as one line: what was run or touched, and the telling part of what came back. */
function callLine(c: CallInfo, base: Base, after: ReadonlySet<string>, withResult: boolean): CallLine {
  const name = shortTool(c.name);
  const cmd = inputCommand(c.name, c.input);
  const op = opOf(c.name, c.input);
  const line: CallLine = { text: '', ref: '', shell: false, edit: false, look: false, mutates: false, described: false, out: false, said: [] };
  let s: string;
  let todo: string | undefined;
  if (cmd !== undefined) {
    line.shell = true;
    line.mutates = MUTATES.test(cmd.length > 600 ? cmd.slice(0, 600) : cmd);
    s = `$ ${oneLine(stripCd(cmd, base), CMD_CAP)}`;
    const note = typeof c.input === 'object' && c.input !== null ? (c.input as Record<string, unknown>).description : undefined;
    if (typeof note === 'string' && note.length > 3 && note.length <= 90) {
      s += `  # ${note.replace(/\s+/g, ' ').trim()}`;
      line.described = true;
    }
    line.said = saidIn(cmd);
  } else {
    const named = inputPaths(c.input);
    const shown = named.slice(0, 2).map((p) => relTo(p, base.root));
    const change = op === 'edit' || op === 'write' ? changeGist(c.input, GIST_CAP) : '';
    todo = named.length === 0 ? checklistOf(c.input) : undefined;
    // A tool named like a write that puts nothing in a file (a todo list) is shown like any other tool.
    if ((op === 'edit' || op === 'write') && (named.length > 0 || change.length > 0)) {
      line.edit = true;
      s = shown.length > 0 ? `${op} ${shown.join(', ')}${named.length > 2 ? ` +${named.length - 2}` : ''}` : op;
      if (change.length > 0) s += `: ${change}`;
    } else if (todo !== undefined) {
      // a todo list: the step under way and how far along it is (the State part holds the latest list whole);
      // what came back only says the list was saved
      s = `${name} ${oneLine(todoGist(todo), CMD_CAP)}`;
    } else {
      line.look = op === 'read' || op === 'search';
      const rest = argGist(c.input, named, Math.max(0, CMD_CAP - shown.join(', ').length - name.length - 4));
      s = name;
      if (shown.length > 0) s += ` ${shown.join(', ')}${named.length > 2 ? ` +${named.length - 2}` : ''}`;
      if (rest.length > 0) s += shown.length > 0 ? ` · ${rest}` : ` ${rest}`;
      if (typeof c.input === 'object' && c.input !== null) {
        for (const k of Object.keys(c.input as Record<string, unknown>)) if (NOTE_KEY.test(k)) line.described = true;
      }
    }
  }
  if (c.error) s += ` ✗ ${resultGist(c, after, GIST_CAP)}`;
  else if (withResult && !line.edit && todo === undefined) {
    const g = resultGist(c, after, GIST_CAP);
    if (g.length > 0) {
      s += ` → ${g}`;
      line.out = true;
    }
  }
  // The ref of the result, so what a listed call returned is one recall away.
  if (c.rMsg !== -1 && c.rText.length > 200) line.ref = ` [m${c.rMsg}.${c.rBlock}]`;
  line.text = s;
  return line;
}

/** What a call acts on: the command, the file, or the tool with its arguments. Two calls with the same target do the same thing. */
function targetOf(c: CallInfo): string {
  const cmd = inputCommand(c.name, c.input);
  if (cmd !== undefined) return 'c:' + (cmd.length > 200 ? cmd.slice(0, 200) : cmd);
  const op = opOf(c.name, c.input);
  const path = inputPaths(c.input)[0];
  if (path !== undefined) return (op === 'edit' || op === 'write' ? 'e:' : 'r:') + path;
  return c.name + ':' + (c.text.length > 200 ? c.text.slice(0, 200) : c.text);
}

const sizeOf = (t: Turn): number => {
  let n = 0;
  for (const a of t.asks) n += a.text.length;
  for (const a of t.notes) n += a.text.length;
  for (const a of t.answer) n += a.text.length;
  for (const c of t.calls) n += c.text.length + c.rText.length;
  return n;
};

/**
 * Every line the digest may show, with its features. Work on a turn is
 * bounded by how far back it is: recent turns are read in full, older ones
 * only for what was asked and how it ended, the oldest not at all (they stay
 * in the archive). So the cost does not grow with the length of the chat.
 */
export function buildLines(turns: readonly Turn[], base: Base, refs = true): Lines {
  const units: Unit[] = [];
  const heads: number[] = turns.map(() => -1);
  const vocab = new Map<string, number>();
  const firstProse: number[] = [];
  const lastProse: number[] = [];
  const lastAsk: number[] = [];
  const seenIn: number[] = [];
  const wordWeight: number[] = [];
  const T = turns.length;

  const idOf = (w: string): number => {
    let id = vocab.get(w);
    if (id === undefined) {
      id = vocab.size;
      vocab.set(w, id);
      firstProse.push(-1);
      lastProse.push(-1);
      lastAsk.push(-1);
      seenIn.push(0);
      wordWeight.push(HAS_NUM.test(w) || w.indexOf('_') !== -1 || w.length >= 10 ? 2 : 1);
    }
    return id;
  };

  // distance of each turn from the end, in characters of everything after it
  const dist: number[] = new Array<number>(T).fill(0);
  let acc = 0;
  for (let i = T - 1; i >= 0; i--) {
    dist[i] = acc;
    acc += sizeOf(turns[i]!);
  }

  const add = (
    ti: number,
    group: Group,
    note: { msg: number; block: number },
    line: number,
    text: string,
    mark: number,
    x: number[],
    prose: boolean,
    ask: boolean,
  ): Unit => {
    const words: number[] = [];
    for (const w of wordsOf(text)) {
      const id = idOf(w);
      words.push(id);
      seenIn[id]!++;
      if (prose) {
        if (firstProse[id] === -1) firstProse[id] = ti;
        lastProse[id] = ti;
        if (ask) lastAsk[id] = ti;
      }
    }
    const u: Unit = {
      ti,
      turn: turns[ti]!.n,
      group,
      msg: note.msg,
      block: note.block,
      line,
      text,
      cost: text.length + mark + 1,
      x,
      words,
      head: false,
      later: false,
    };
    units.push(u);
    return u;
  };

  const proseLines = (ti: number, group: Group, notes: readonly Note[], limit: number, said: boolean): void => {
    for (let ni = 0; ni < notes.length; ni++) {
      const note = notes[ni]!;
      let ps = piecesOf(note.text);
      const total = ps.length;
      // far back, only the opening and the close of a message are read
      if (ps.length > limit) ps = [...ps.slice(0, Math.ceil(limit * 0.6)), ...ps.slice(ps.length - Math.floor(limit * 0.4))];
      for (let k = 0; k < ps.length; k++) {
        const p = ps[k]!;
        const x = blank();
        const at = k < Math.ceil(limit * 0.6) ? k : total - (ps.length - k);
        if (at === 0) x[F.first] = 1;
        if (at < 3) x[F.early] = 1;
        if (at === total - 1 && total > 1) x[F.last] = 1;
        if (total <= 3) x[F.blockShort] = 1;
        else if (total > 30) x[F.blockLong] = 1;
        if (said) x[F.said] = 1;
        shape(x, p.text, p.label, p.intro);
        const u = add(ti, group, note, k, p.text, MARK_LEN, x, true, group === 'ask');
        if (group === 'ask') {
          if (ni === 0 && heads[ti] === -1 && (x[F.tag] === 0 || k === ps.length - 1)) {
            u.head = true;
            u.cost = headCost(u.turn, u.text);
            heads[ti] = units.length - 1;
          } else if (ni > 0 && k === 0) {
            u.later = true;
            u.cost += 6;
          }
        }
      }
    }
  };

  // the last call that does each thing: an earlier one with the same target is repeated later
  const lastDone = new Map<string, CallInfo>();
  for (let ti = 0; ti < T; ti++) {
    if (dist[ti]! > REACH.near) continue;
    for (const c of turns[ti]!.calls) lastDone.set(targetOf(c), c);
  }

  for (let ti = 0; ti < T; ti++) {
    const turn = turns[ti]!;
    const d = dist[ti]!;
    const near = d <= REACH.near;
    if (!near && d > REACH.far && ti !== 0) continue;
    const from = units.length;
    proseLines(ti, 'ask', turn.asks, near ? 400 : 6, false);
    if (turn.unfinished) {
      if (near) proseLines(ti, 'note', [...turn.notes, ...turn.answer], 400, false);
    } else {
      if (near) proseLines(ti, 'note', turn.notes, 400, false);
      proseLines(ti, 'reply', turn.answer, near ? 400 : 6, false);
    }
    if (near) {
      // what the assistant wrote straight after each result: the words it carried forward
      const texts = [...turn.notes, ...turn.answer].sort((a, b) => a.msg - b.msg || a.block - b.block);
      let next = 0;
      let afterMsg = -2;
      let after = new Set<string>();
      for (const c of turn.calls) {
        const edge = c.rMsg === -1 ? Infinity : c.rMsg;
        while (next < texts.length && texts[next]!.msg <= edge) next++;
        const follow = texts[next];
        if (follow === undefined) after = new Set();
        else if (follow.msg !== afterMsg) {
          afterMsg = follow.msg;
          after = new Set(wordsOf(follow.text.length > 1500 ? follow.text.slice(0, 1500) : follow.text, 200));
        }
        const l = callLine(c, base, after, true);
        const x = blank();
        if (l.shell) x[F.shell] = 1;
        if (l.edit) x[F.edit] = 1;
        if (l.look) x[F.look] = 1;
        if (c.error) x[F.failed] = 1;
        if (l.out) x[F.out] = 1;
        if (l.mutates) x[F.mutates] = 1;
        if (l.described) x[F.described] = 1;
        if (lastDone.get(targetOf(c)) !== c) {
          if (l.shell) x[F.rerun] = 1;
          else if (l.edit) x[F.reedit] = 1;
          else x[F.reread] = 1;
        }
        // Measured with its ref, as the weights were fitted; shown without it when there is nothing to recall with.
        shape(x, l.text + l.ref, false);
        add(ti, 'call', c, 0, refs ? l.text + l.ref : l.text, MARK_LEN, x, false, false);
        for (let k = 0; k < l.said.length; k++) {
          const sx = blank();
          sx[F.said] = 1;
          if (k === 0) sx[F.first] = 1;
          if (k < 3) sx[F.early] = 1;
          if (l.said.length <= 3) sx[F.blockShort] = 1;
          shape(sx, l.said[k]!, false);
          add(ti, 'note', c, 1 + k, `wrote: ${l.said[k]!}`, MARK_LEN, sx, true, false);
        }
      }
    }
    // how far back: 0 at the end, 1 a full reach back; beyond that `far` grows
    const age = Math.min(1, d / REACH.near);
    const far = d > REACH.near ? Math.min(1, Math.log2(d / REACH.near) / 3) : 0;
    const busy = Math.min(1, turn.calls.length / 20);
    const turnsBack = Math.min(1, (T - 1 - ti) / 20);
    for (let i = from; i < units.length; i++) {
      const x = units[i]!.x;
      x[F.age] = age;
      x[F.age2] = age * age;
      x[F.far] = far;
      x[F.turnsBack] = turnsBack;
      x[F.busy] = busy;
      if (ti === T - 1) x[F.newest] = 1;
      if (ti >= T - 3) x[F.recent] = 1;
      if (ti === 0) x[F.oldest] = 1;
    }
  }

  for (const u of units) {
    const n = u.words.length;
    if (n === 0) continue;
    let fwd = 0;
    let fwdUser = 0;
    let back = 0;
    let rare = 0;
    for (const id of u.words) {
      if (lastProse[id]! > u.ti) fwd++;
      if (lastAsk[id]! > u.ti) fwdUser++;
      if (firstProse[id]! !== -1 && firstProse[id]! < u.ti) back++;
      if (seenIn[id]! <= 1) rare++;
    }
    u.x[F.fwd] = fwd / n;
    u.x[F.fwdUser] = fwdUser / n;
    u.x[F.back] = back / n;
    u.x[F.rare] = rare / n;
  }
  return { units, heads, wordWeight };
}
