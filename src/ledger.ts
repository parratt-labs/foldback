import { bareFiles, basename, identifiers, paths as findPaths, rawUrls, urlKey } from './anchors.js';
import { isObj, unwrapResult } from './normalize.js';
import type { Turn } from './turns.js';

export type Op = 'read' | 'edit' | 'write' | 'search' | 'run' | 'other';

export interface FileEntry {
  path: string;
  read: number;
  edit: number;
  write: number;
  search: number;
  run: number;
  /** Turn it was last touched in. */
  last: number;
  /** Turn it was last written or edited in; 0 when it was only read. */
  lastChange: number;
  /** Turn the person or the assistant last named it in their own words; 0 when they never did. */
  said: number;
  /** Position of the last tool call that touched it, to order files within a turn. */
  order: number;
  /** Names defined in the text written to it, with counts. */
  symbols: Map<string, number>;
}

export interface CommandEntry {
  head: string;
  count: number;
  failed: number;
  last: number;
  example: string;
}

/** A folder commands were run from. */
export interface DirEntry {
  dir: string;
  count: number;
  last: number;
}

export interface WebEntry {
  /** The address as it was written, with its scheme. */
  url: string;
  count: number;
  last: number;
}

export interface ErrorEntry {
  turn: number;
  msg: number;
  block: number;
  tool: string;
  target: string;
  line: string;
  count: number;
  resolved: boolean;
}

export interface StateEntry {
  tool: string;
  turn: number;
  msg: number;
  block: number;
  text: string;
  /** Later calls to the same tool that only changed part of the state. */
  later: number;
}

export interface Ledger {
  files: FileEntry[];
  commands: CommandEntry[];
  /** Folders commands were run from, most used first. */
  dirs: DirEntry[];
  web: WebEntry[];
  errors: ErrorEntry[];
  state: StateEntry[];
  /** Code identifiers the person and the assistant used, most relevant first. */
  terms: string[];
  lastTurn: number;
}

const EDITOR_COMMANDS: Record<string, Op> = {
  view: 'read',
  create: 'write',
  str_replace: 'edit',
  insert: 'edit',
  undo_edit: 'edit',
};

/** What a tool call does to the files it names, judged from the tool name. */
export function opOf(name: string, input: unknown): Op {
  if (isObj(input) && typeof input.command === 'string' && typeof input.path === 'string') {
    const o = EDITOR_COMMANDS[input.command];
    if (o !== undefined) return o;
  }
  const n = name.toLowerCase();
  if (/edit|replace|patch|apply|insert|modify/.test(n)) return 'edit';
  if (/write|create|save/.test(n)) return 'write';
  if (/read|view|open|cat\b|fetch|show|load/.test(n)) return 'read';
  if (/grep|glob|search|find|list|(?:^|_)ls(?:$|_)/.test(n)) return 'search';
  if (/bash|shell|exec|terminal|run|command|powershell|script|python/.test(n)) return 'run';
  return 'other';
}

const PATH_KEY =
  /^(?:file_?path|path|paths|file|files|filename|file_?name|notebook_path|target_file|relative_path|absolute_path|old_path|new_path|destination|dest|dir|directory|cwd|folder)$/i;

function looksLikePath(s: string): boolean {
  if (s.length < 2 || s.length > 400) return false;
  if (/[\n\r\t]/.test(s) || /^[a-z]+:\/\//i.test(s)) return false;
  return s.indexOf('/') !== -1 || /\.[A-Za-z0-9]{1,8}$/.test(s);
}

/** File paths a tool call names in its input. */
export function inputPaths(input: unknown): string[] {
  const out: string[] = [];
  const walk = (v: unknown, depth: number): void => {
    if (!isObj(v)) return;
    for (const k of Object.keys(v)) {
      const x = v[k];
      if (typeof x === 'string') {
        if (PATH_KEY.test(k) && looksLikePath(x)) out.push(x);
      } else if (Array.isArray(x)) {
        for (const y of x) {
          if (typeof y === 'string') {
            if (PATH_KEY.test(k) && looksLikePath(y)) out.push(y);
          } else if (depth < 2) walk(y, depth + 1);
        }
      } else if (depth < 2) walk(x, depth + 1);
    }
  };
  walk(input, 0);
  return out;
}

const COMMAND_KEY = /^(?:command|cmd|script|shell_command|bash_command)$/i;
/** A command that starts by changing folder. */
const CD_RE = /^\s*cd\s+(?:"([^"]+)"|'([^']+)'|([^\s;&|]+))\s*(?:&&|;)/;

/** The shell command a tool call runs, when it runs one. */
export function inputCommand(name: string, input: unknown): string | undefined {
  if (typeof input === 'string') {
    return /bash|shell|exec|terminal/i.test(name) ? input : undefined;
  }
  if (!isObj(input)) return undefined;
  for (const k of Object.keys(input)) {
    const v = input[k];
    if (typeof v !== 'string' || !COMMAND_KEY.test(k)) continue;
    if (typeof input.path === 'string' && EDITOR_COMMANDS[v] !== undefined) return undefined;
    return v;
  }
  return undefined;
}

const PREFIX = /^(?:cd\s+(?:"[^"]*"|'[^']*'|\S+)\s*(?:&&|;)\s*|export\s+[A-Za-z_][A-Za-z0-9_]*=(?:"[^"]*"|'[^']*'|[^\s;&]*)\s*(?:&&|;)\s*|source\s+\S+\s*(?:&&|;)\s*|set\s+-[a-z]+\s*(?:&&|;)?\s*|[A-Za-z_][A-Za-z0-9_]*=(?:"[^"]*"|'[^']*'|\S*)\s+|sudo\s+|time\s+|nohup\s+)/;
const INTERPRETER = /^(?:python[\d.]*|node|bun|deno|ruby|perl|php|bash|sh|zsh|npx|bunx|tsx|ts-node|uv|pipx|go|cargo|make|just)$/;

/** The program and subcommand of a shell command: `git commit`, `npm run build`, `python train.py`. */
export function commandHead(cmd: string): string {
  let s = cmd.trim();
  for (let i = 0; i < 8; i++) {
    const m = PREFIX.exec(s);
    if (m === null) break;
    s = s.slice(m[0].length);
  }
  const nl = s.indexOf('\n');
  const line = nl === -1 ? s : s.slice(0, nl);
  const toks = line.split(/\s+/).filter((t) => t.length > 0);
  const first = toks[0];
  if (first === undefined) return '';
  const out = [basename(first)];
  const second = toks[1];
  if (second !== undefined && /^[A-Za-z][\w:.\-/]*$/.test(second)) {
    const plain = second.indexOf('/') === -1 && second.indexOf('.') === -1;
    if (plain) {
      out.push(second);
      const third = toks[2];
      if (/^(?:run|exec|x|compose)$/.test(second) && third !== undefined && /^[A-Za-z][\w:.\-]*$/.test(third)) {
        out.push(third);
      }
    } else if (INTERPRETER.test(out[0]!)) out.push(basename(second));
  }
  return out.join(' ').slice(0, 60);
}

const ERROR_WORD =
  /error|exception|failed|failure|fatal|denied|not found|no such|cannot|can't|unable|invalid|panic|refused|timed? ?out|unexpected|undefined|traceback/i;

/** A heading drawn with rules, like `==== FAILURES ====`: it names a part of the report, not the error. */
const BANNER = /^([=\-_*#~+])\1{2,}\s.*\s\1{3,}$/;

/** The most telling line of a failed tool result. */
export function errorLine(raw: string): string {
  const text = unwrapResult(raw);
  const head = text.length > 20000 ? text.slice(0, 20000) : text;
  const lines = head.split('\n');
  let first = '';
  let best = '';
  let banner = '';
  const traceback = head.indexOf('Traceback (most recent call last)') !== -1;
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i]!.trim();
    if (l.length === 0) continue;
    if (first.length === 0 && !/^exit code\b/i.test(l)) first = l;
    if (ERROR_WORD.test(l) && !/^exit code\b/i.test(l) && !/^traceback/i.test(l)) {
      // the error itself comes under the banner; the banner is kept only for want of anything better
      if (BANNER.test(l)) {
        if (banner.length === 0) banner = l;
        continue;
      }
      best = l;
      if (!traceback) break;
    }
  }
  const pick = (best || banner || first || (lines[0] ?? '').trim()).replace(/\s{2,}/g, ' ');
  return pick.length > 220 ? pick.slice(0, 217) + '...' : pick;
}

const BODY_KEY =
  /^(?:new_string|new_str|content|contents|file_text|insert_text|new_content|new_source|patch|diff|code|body|replacement)$/i;
const DEF_RE =
  /\b(?:function\*?|class|interface|type|enum|def|struct|trait|impl|fn|func|const|let|var|module|namespace)\s+([A-Za-z_$][\w$]{2,})/g;
const NOT_A_NAME = new Set([
  'function', 'class', 'return', 'true', 'false', 'null', 'undefined', 'string', 'number', 'boolean',
  'this', 'self', 'none', 'async', 'await', 'static', 'public', 'private', 'default', 'export', 'import',
  'new', 'for', 'the', 'and', 'not', 'any', 'void', 'object', 'unknown', 'never', 'from',
]);

/** Every string a tool was called with (values only), each capped so one huge input cannot dominate. */
export function inputStrings(input: unknown): string[] {
  const out: string[] = [];
  const walk = (v: unknown, depth: number): void => {
    if (typeof v === 'string') {
      if (v.length > 0) out.push(v.length > 40000 ? v.slice(0, 40000) : v);
    } else if (depth < 4) {
      if (Array.isArray(v)) for (const x of v) walk(x, depth + 1);
      else if (isObj(v)) for (const k of Object.keys(v)) walk(v[k], depth + 1);
    }
  };
  walk(input, 0);
  return out;
}

const QUOTED_PATH = /["']((?:~|\.{1,2})?\/[^"'\n]{1,300})["']/g;
const HAS_EXT = /\.[A-Za-z0-9]{1,8}$/;

/** A path in a shell command: not part of a variable, a glob or a URL. */
const CMD_PATH =
  /(?<![\w$*?{}()[\]@.+\-/~:])(?:(?:~|\.{1,2})?(?:\/[\w@.+\-()[\]]+)+|[\w@.+\-]+(?:\/[\w@.+\-()[\]]+)+)(?![\w$*?{/])/g;

/** Files a shell command names. Only names with an extension count, so programs and folders are left out. */
export function commandPaths(command: string): string[] {
  const cmd = command.length > 4000 ? command.slice(0, 4000) : command;
  const out = new Set<string>();
  QUOTED_PATH.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = QUOTED_PATH.exec(cmd)) !== null) {
    const p = m[1]!;
    if (HAS_EXT.test(p) && !/[*?$`{]/.test(p)) out.add(p);
  }
  const rest = cmd.replace(QUOTED_PATH, ' ');
  CMD_PATH.lastIndex = 0;
  while ((m = CMD_PATH.exec(rest)) !== null) {
    // `curl -F file=@path` and `-d @path` put an @ in front of the file
    const p = m[0].replace(/[.,;:]+$/, '').replace(/^@(?=[\w./~])/, '');
    if (HAS_EXT.test(basename(p)) && /[A-Za-z]/.test(basename(p)) && !p.startsWith('/dev/')) out.add(p);
  }
  // Files named without a folder: `node build.mjs`, `cat out.json`.
  for (const b of bareFiles(rest)) {
    let dup = false;
    for (const p of out) if (p === b || p.endsWith('/' + b)) dup = true;
    if (!dup) out.add(b);
  }
  return [...out].slice(0, 8);
}

/** Throwaway places: a change there is not a change to the work. */
const SCRATCH = /^(?:\/tmp\/|\/var\/tmp\/|\/private\/tmp\/|\/private\/var\/folders\/|\/var\/folders\/|\/dev\/)/;
export const isScratch = (path: string): boolean => SCRATCH.test(path);

/** What a shell command does to a file. `capture` is the output of a program sent to a file. */
export type ChangeOp = 'edit' | 'write' | 'revert' | 'restore' | 'remove' | 'capture';

/** One file a shell command changes. `path` is `*` when it acts on the whole working tree. */
export interface ShellChange {
  path: string;
  op: ChangeOp;
  /** The script that makes the change, when it is made by one (`python - <<EOF … open(path, 'w')`). */
  code?: string;
}

export interface ShellEffect {
  changes: ShellChange[];
  /** It ran a program, as opposed to only looking at files or only changing them. */
  ran: boolean;
}

const REDIR = '\u0001';

/** A shell text as its simple commands, each a list of words. Quotes group; nothing is expanded. */
export function simpleCommands(shell: string): string[][] {
  const cmds: string[][] = [];
  let words: string[] = [];
  let cur = '';
  let has = false;
  let quote = '';
  const endWord = (): void => {
    if (has) words.push(cur);
    cur = '';
    has = false;
  };
  const endCmd = (): void => {
    endWord();
    if (words.length > 0) cmds.push(words);
    words = [];
  };
  const n = shell.length;
  for (let i = 0; i < n; i++) {
    const ch = shell[i]!;
    if (quote !== '') {
      if (ch === quote) quote = '';
      else if (ch === '\\' && quote === '"' && i + 1 < n) cur += shell[++i]!;
      else cur += ch;
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      has = true;
    } else if (ch === '\\' && i + 1 < n) {
      i++;
      if (shell[i] !== '\n') {
        cur += shell[i]!;
        has = true;
      }
    } else if (ch === ' ' || ch === '\t') endWord();
    else if (ch === '\n' || ch === ';' || ch === '(' || ch === ')') endCmd();
    else if (ch === '&') {
      if (shell[i + 1] === '>') continue; // `&> file`: the redirect that follows does the work
      if (shell[i + 1] === '&') i++;
      endCmd();
    } else if (ch === '|') {
      if (shell[i + 1] === '|' || shell[i + 1] === '&') i++;
      endCmd();
    } else if (ch === '>' || ch === '<') {
      // a descriptor in front (`2>`) belongs to the redirect, not to the words
      if (has && /^\d+$/.test(cur)) {
        cur = '';
        has = false;
      } else endWord();
      let op = ch;
      if (shell[i + 1] === ch) {
        op += ch;
        i++;
      }
      if (shell[i + 1] === '&') {
        // `2>&1`: another descriptor, not a file
        i++;
        while (i + 1 < n && /[\d-]/.test(shell[i + 1]!)) i++;
      } else words.push(REDIR + op);
    } else {
      cur += ch;
      has = true;
    }
  }
  endCmd();
  return cmds;
}

const HEREDOC_ALL = /<<-?[ \t]*(['"]?)([A-Za-z_][A-Za-z0-9_]*)\1([^\n]*)\n([\s\S]*?)\n[ \t]*\2(?![A-Za-z0-9_])/g;
const INLINE_CODE =
  /(?:^|[\s;&|(])(?:python[\d.]*|node|bun|deno|ruby|perl|php)\b[^\n;&|]*?\s-(?:c|e)\s+(?:"((?:[^"\\]|\\[\s\S])*)"|'([^']*)')/g;
/** A call in a script that writes a file; the group that matched holds what names the file. */
const CODE_WRITE =
  /\bopen\(\s*([^,()\n]+?)\s*,\s*(?:mode\s*=\s*)?["'][wax]|((?:Path|PurePath)\(\s*[^()\n]+?\s*\)|[A-Za-z_][\w.]*)\.write_(?:text|bytes)\(|\b(?:writeFileSync|writeFile|appendFileSync)\(\s*([^,()\n]+?)\s*,|\bFile\.write\(\s*([^,()\n]+?)\s*,|\bfile_put_contents\(\s*([^,()\n]+?)\s*,/g;
const QUOTED = /^[rbfu]?(["'`])([^"'`\n{}]+)\1$/;

/** The file a script expression names: a quoted path, `Path('…')`, or a variable set to one. */
function literalPath(expr: string, code: string): string | undefined {
  let e = expr.trim();
  const wrapped = /^(?:Path|PurePath)\(\s*(.+?)\s*\)$/.exec(e);
  if (wrapped !== null) e = wrapped[1]!;
  const q = QUOTED.exec(e);
  if (q !== null) return q[2];
  if (!/^[A-Za-z_]\w*$/.test(e)) return undefined;
  const set = new RegExp(`(?:^|[\\n;])\\s*${e}\\s*=\\s*(?:(?:Path|PurePath)\\(\\s*)?[rbfu]?(["'\`])([^"'\`\\n{}]+)\\1`).exec(code);
  return set !== null ? set[2] : undefined;
}

/** A command with the text of its heredocs left out: `cat > a.py << 'EOF' …(12 lines)`. */
export function withoutHeredocs(command: string): string {
  HEREDOC_ALL.lastIndex = 0;
  return command.replace(HEREDOC_ALL, (_m: string, q: string, tag: string, rest: string, body: string) => {
    const n = body.split('\n').length;
    return `<< ${q}${tag}${q}${rest} …(${n} line${n === 1 ? '' : 's'})`;
  });
}

const LOOKS =
  /^(?:cat|bat|sed|gsed|grep|egrep|fgrep|rg|ag|ack|ls|ll|find|fd|head|tail|nl|wc|awk|gawk|cut|sort|uniq|tr|tree|which|whereis|type|pwd|echo|printf|file|stat|diff|cmp|less|more|true|false|cd|pushd|popd|export|source|\.|set|unset|test|\[|xargs|tee|basename|dirname|realpath|readlink|date|printenv|whoami|hostname|uname|du|df|id|sleep|wait|read|column|jq|yq|xxd|hexdump|strings|md5sum|sha256sum|shasum|man|history|alias|ps|lsof)$/;
const NOT_A_RUN = /^(?:rm|rmdir|mv|cp|mkdir|touch|chmod|chown|ln|patch|git|gh|kill|pkill|killall|tar|unzip|zip|gzip|gunzip|wget)$/;
const INSTALLER = /^(?:pip[\d.]*|npm|pnpm|yarn|bun|uv|poetry|conda|mamba|apt|apt-get|brew|gem|bundle|composer|cargo|go)$/;
const INSTALLS = /^(?:install|i|add|remove|rm|uninstall|ci|sync|update|upgrade|get|link|unlink|publish|init|login|logout|config|cache|pip|mod)$/;
const WRAPPER = /^(?:sudo|time|nohup|command|env|exec|timeout|nice|stdbuf)$/;

/**
 * What a shell command does besides print: the files it changes, and whether
 * it runs a program. Read from the command text alone: in-place edits
 * (`sed -i`), redirects, scripts that write a file, and git commands that put
 * files back.
 */
export function shellEffect(command: string): ShellEffect {
  const changes: ShellChange[] = [];
  if (command.length < 2) return { changes, ran: false };
  const cmd = command.length > 20000 ? command.slice(0, 20000) : command;
  const seen = new Set<string>();
  const add = (path: string, op: ChangeOp, code?: string): void => {
    const p = path.trim().replace(/[,;]+$/, '');
    const k = p === '*' ? `*${op}` : p;
    if (p.length === 0 || p === '-' || p === '/dev/null' || seen.has(k)) return;
    if (p !== '*' && /[$`*?&<>|]/.test(p)) return;
    seen.add(k);
    changes.push(code !== undefined ? { path: p, op, code } : { path: p, op });
  };

  // Scripts given inline: a heredoc body, or the text after `python -c`.
  const codes: string[] = [];
  HEREDOC_ALL.lastIndex = 0;
  const shell = cmd.replace(HEREDOC_ALL, (_m: string, _q: string, _tag: string, rest: string, body: string) => {
    codes.push(body);
    return ` ${rest}\n`;
  });
  INLINE_CODE.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = INLINE_CODE.exec(shell)) !== null) codes.push(m[1] ?? m[2] ?? '');
  for (const code of codes) {
    if (code.length < 8) continue;
    CODE_WRITE.lastIndex = 0;
    while ((m = CODE_WRITE.exec(code)) !== null) {
      const expr = (m[1] ?? m[2] ?? m[3] ?? m[4] ?? m[5] ?? '').trim();
      const p = literalPath(expr, code);
      if (p === undefined) continue;
      // named twice: read, then written back (a variable that holds the path: set, read, written)
      let twice = code.indexOf(p) !== code.lastIndexOf(p);
      if (!twice && /^[A-Za-z_]\w*$/.test(expr)) twice = (code.match(new RegExp(`\\b${expr}\\b`, 'g')) ?? []).length >= 3;
      add(p, twice ? 'edit' : 'write', code);
    }
  }

  let ran = false;
  for (const all of simpleCommands(shell)) {
    const redirs: { target: string; append: boolean }[] = [];
    const plain: string[] = [];
    for (let k = 0; k < all.length; k++) {
      const w = all[k]!;
      if (w.charCodeAt(0) !== 1) plain.push(w);
      else {
        const target = all[++k];
        if (target !== undefined && w !== REDIR + '<' && w !== REDIR + '<<') redirs.push({ target, append: w === REDIR + '>>' });
      }
    }
    let s = 0;
    while (s < plain.length && (/^[A-Za-z_][A-Za-z0-9_]*=/.test(plain[s]!) || WRAPPER.test(plain[s]!))) s++;
    const prog = plain[s] !== undefined ? basename(plain[s]!) : '';
    const args = plain.slice(s + 1);
    const authored = prog === 'cat' || prog === 'echo' || prog === 'printf';
    for (const r of redirs) add(r.target, authored ? (r.append ? 'edit' : 'write') : 'capture');
    if (prog.length === 0) continue;

    if (prog === 'sed' || prog === 'gsed' || prog === 'perl') {
      let inPlace = false;
      let script = prog === 'perl';
      const files: string[] = [];
      for (let k = 0; k < args.length; k++) {
        const a = args[k]!;
        if (a === '--in-place' || a.startsWith('--in-place=')) inPlace = true;
        else if (a === '--expression' || a === '--file') {
          script = true;
          k++;
        } else if (/^-[A-Za-z]/.test(a)) {
          if (/^-[A-Za-z]*i/.test(a)) {
            inPlace = true;
            if (prog !== 'perl' && args[k + 1] === '') k++; // BSD sed: -i ''
          }
          if (/^-[A-Za-z]*[ef]$/.test(a)) {
            script = true;
            k++;
          }
        } else if (!a.startsWith('--')) files.push(a);
      }
      if (inPlace) {
        if (!script) files.shift();
        for (const f of files) add(f, 'edit');
      }
    } else if (prog === 'git') {
      let k = 0;
      while (k < args.length && args[k]!.startsWith('-')) k += args[k] === '-C' || args[k] === '-c' ? 2 : 1;
      const sub = args[k] ?? '';
      const rest = args.slice(k + 1);
      if (sub === 'checkout' || sub === 'restore') {
        const dd = rest.indexOf('--');
        const named = (dd !== -1 ? rest.slice(dd + 1) : rest).filter((a) => !a.startsWith('-'));
        for (const f of named) {
          if (f === '.') add('*', 'revert');
          else if (dd !== -1 || f.indexOf('/') !== -1 || HAS_EXT.test(f)) add(f, 'revert');
        }
      } else if (sub === 'stash') {
        const what = rest[0];
        if (what === undefined || what === 'push' || what === 'save' || what.startsWith('-')) add('*', 'revert');
        else if (what === 'pop' || what === 'apply') add('*', 'restore');
      } else if (sub === 'reset' && rest.indexOf('--hard') !== -1) add('*', 'revert');
      else if (sub === 'clean') add('*', 'remove');
      else if (/^(?:apply|am|cherry-pick|revert|merge|rebase|pull)$/.test(sub)) add('*', 'edit');
      else if (sub === 'rm') for (const f of rest) if (!f.startsWith('-')) add(f, 'remove');
    } else if (prog === 'patch') add('*', 'edit');
    else if (prog === 'rm') {
      for (const f of args) if (!f.startsWith('-')) add(f, 'remove');
    } else if (prog === 'mv' || prog === 'cp') {
      const named = args.filter((a) => !a.startsWith('-'));
      if (named.length >= 2) {
        if (prog === 'mv') for (const f of named.slice(0, -1)) add(f, 'remove');
        add(named[named.length - 1]!, 'write');
      }
    }

    if (LOOKS.test(prog) || NOT_A_RUN.test(prog)) continue;
    if (INSTALLER.test(prog) && INSTALLS.test(args[0] ?? '')) continue;
    if (/^python[\d.]*$/.test(prog) && args[0] === '-m' && /^pip[\d.]*$/.test(args[1] ?? '')) continue;
    ran = true;
  }
  return { changes, ran };
}

function definedNames(input: unknown, into: Map<string, number>): void {
  if (!isObj(input)) return;
  for (const k of Object.keys(input)) {
    const v = input[k];
    if (typeof v !== 'string' || !BODY_KEY.test(k)) continue;
    const body = v.length > 60000 ? v.slice(0, 60000) : v;
    DEF_RE.lastIndex = 0;
    let m: RegExpExecArray | null;
    while ((m = DEF_RE.exec(body)) !== null) {
      const name = m[1]!;
      if (!NOT_A_NAME.has(name.toLowerCase())) into.set(name, (into.get(name) ?? 0) + 1);
    }
  }
}

const STATUS_KEY = /^(?:status|state|done|completed|checked)$/i;
const LABEL_KEY = /^(?:content|title|text|task|description|subject|name|step|item|label)$/i;

function checklist(items: unknown[]): string | undefined {
  const lines: string[] = [];
  for (const it of items) {
    if (!isObj(it)) return undefined;
    let label: string | undefined;
    let status: unknown;
    for (const k of Object.keys(it)) {
      const v = it[k];
      if (label === undefined && typeof v === 'string' && LABEL_KEY.test(k)) label = v;
      else if (status === undefined && STATUS_KEY.test(k)) status = v;
    }
    if (label === undefined) return undefined;
    const s = typeof status === 'string' ? status.toLowerCase() : status === true ? 'done' : '';
    const box = /^(?:completed|complete|done|finished|closed)$/.test(s)
      ? '[x]'
      : /progress|active|doing|started|current/.test(s)
        ? '[>]'
        : '[ ]';
    lines.push(`${box} ${label.replace(/\s+/g, ' ').trim()}`);
  }
  return lines.length > 0 ? lines.join('\n') : undefined;
}

/** The todo list a tool call's input holds, one item a line, when every item has a status; otherwise undefined. */
export function checklistOf(input: unknown): string | undefined {
  if (!isObj(input)) return undefined;
  for (const k of Object.keys(input)) {
    const v = input[k];
    if (!Array.isArray(v) || v.length === 0) continue;
    if (!v.every((it) => isObj(it) && Object.keys(it).some((x) => STATUS_KEY.test(x)))) continue;
    const c = checklist(v);
    if (c !== undefined) return c;
  }
  return undefined;
}

/** Render a state tool's input: a checklist when it holds a list of items, the plan text when it holds one. */
export function stateText(input: unknown): { text: string; full: boolean } {
  if (typeof input === 'string') return { text: input, full: input.length >= 80 };
  if (!isObj(input)) return { text: '', full: false };
  let longest = '';
  for (const k of Object.keys(input)) {
    const v = input[k];
    if (Array.isArray(v) && v.length > 0) {
      const c = checklist(v);
      if (c !== undefined) return { text: c, full: true };
    } else if (typeof v === 'string' && v.length > longest.length) longest = v;
  }
  if (longest.length >= 80) return { text: longest, full: true };
  let json = '';
  try {
    json = JSON.stringify(input);
  } catch {
    json = '';
  }
  return { text: json, full: false };
}

/** Weight that falls from 1 for the newest turn towards 0 for old ones. */
export function recency(turn: number, lastTurn: number, halfLife: number): number {
  return 1 / (1 + Math.max(0, lastTurn - turn) / halfLife);
}

function fold(into: FileEntry, f: FileEntry): void {
  into.read += f.read;
  into.edit += f.edit;
  into.write += f.write;
  into.search += f.search;
  into.run += f.run;
  if (f.last > into.last) into.last = f.last;
  if (f.lastChange > into.lastChange) into.lastChange = f.lastChange;
  if (f.said > into.said) into.said = f.said;
  if (f.order > into.order) into.order = f.order;
  for (const [k, v] of f.symbols) into.symbols.set(k, (into.symbols.get(k) ?? 0) + v);
}

/**
 * One file is often spelled several ways: `/home/me/app/src/a.ts`,
 * `~/app/src/a.ts`, `./src/a.ts`, `src/a.ts`. Fold the spellings together
 * where it is clear they are the same file.
 */
export function mergeSpellings(files: FileEntry[]): FileEntry[] {
  // The home folder is the one most absolute paths start with.
  const homes = new Map<string, number>();
  for (const f of files) {
    const m = /^\/(?:Users|home)\/[^/]+\//.exec(f.path);
    if (m !== null) homes.set(m[0], (homes.get(m[0]) ?? 0) + 1);
  }
  let home = '';
  let most = 0;
  for (const [h, c] of homes) {
    if (c > most || (c === most && h < home)) {
      home = h;
      most = c;
    }
  }

  const byPath = new Map<string, FileEntry>();
  const absByBase = new Map<string, FileEntry[]>();
  const relative: FileEntry[] = [];
  for (const f of files) {
    let p = f.path;
    if (p.startsWith('~/') && home.length > 0) p = home + p.slice(2);
    if (!p.startsWith('/') && !p.startsWith('~')) {
      relative.push(f);
      continue;
    }
    const known = byPath.get(p);
    if (known !== undefined) {
      fold(known, f);
      continue;
    }
    f.path = p;
    byPath.set(p, f);
    const base = basename(p);
    let list = absByBase.get(base);
    if (list === undefined) absByBase.set(base, (list = []));
    list.push(f);
  }
  for (const f of relative) {
    const rel = f.path.replace(/^(?:\.{1,2}\/)+/, '');
    const list = absByBase.get(basename(rel));
    let match: FileEntry | undefined;
    let matches = 0;
    if (list !== undefined) {
      for (const g of list) {
        if (g.path.endsWith('/' + rel)) {
          match = g;
          matches++;
        }
      }
    }
    if (matches === 1) {
      fold(match!, f);
      continue;
    }
    const spelled = f.path.replace(/^(?:\.\/)+/, '');
    const known = byPath.get(spelled);
    if (known !== undefined) fold(known, f);
    else {
      f.path = spelled;
      byPath.set(spelled, f);
    }
  }
  return [...byPath.values()];
}

/** Everything the digest lists besides the timeline, gathered in one pass over the tool calls. */
export function buildLedger(turns: readonly Turn[], stateTools: RegExp): Ledger {
  const files = new Map<string, FileEntry>();
  const commands = new Map<string, CommandEntry>();
  const dirs = new Map<string, DirEntry>();
  const web = new Map<string, WebEntry>();
  const errors = new Map<string, ErrorEntry>();
  const errorOrder = new Map<string, number>(); // error key -> index of its last occurrence
  const okTargets = new Map<string, number>(); // "tool\0target" -> index of last success
  const state = new Map<string, StateEntry>();
  const termScore = new Map<string, number>();
  const lastTurn = turns.length > 0 ? turns[turns.length - 1]!.n : 0;
  let order = 0;

  const byBase = new Map<string, FileEntry[]>();
  /** True when `named` (a bare file name or a partial path) can be the file at `full`. */
  const sameFile = (named: string, full: string): boolean => {
    if (named.indexOf('/') === -1) return true;
    const rel = named.replace(/^(?:\.\/)+/, '');
    return full === named || full === rel || full.endsWith('/' + rel);
  };
  /** A tool call touches a file. */
  const touch = (path: string): FileEntry => {
    let f = files.get(path);
    if (f === undefined) {
      f = { path, read: 0, edit: 0, write: 0, search: 0, run: 0, last: 0, lastChange: 0, said: 0, order: 0, symbols: new Map() };
      files.set(path, f);
      const base = basename(path);
      let list = byBase.get(base);
      if (list === undefined) byBase.set(base, (list = []));
      list.push(f);
    }
    f.order = order;
    return f;
  };
  /**
   * The person or the assistant names a file in their own words. Only files a
   * tool has touched are tracked: a name that was only ever talked about is
   * part of the text, not of the file list.
   */
  const say = (named: string, turn: number): void => {
    const list = byBase.get(basename(named));
    if (list === undefined) return;
    // A bare name can fit several files: it then means the one touched last.
    let pick: FileEntry | undefined;
    for (const f of list) {
      if (sameFile(named, f.path) && (pick === undefined || f.order > pick.order)) pick = f;
    }
    if (pick !== undefined) pick.said = turn;
  };
  const dirOf = (dir: string, turn: number): void => {
    if (dir.length < 2 || dir.length > 300 || /[$*`]/.test(dir)) return;
    const d = dir.length > 1 && dir.endsWith('/') ? dir.slice(0, -1) : dir;
    let e = dirs.get(d);
    if (e === undefined) dirs.set(d, (e = { dir: d, count: 0, last: 0 }));
    e.count++;
    e.last = turn;
  };
  const webOf = (raw: string, turn: number, counts: boolean): void => {
    const key = urlKey(raw);
    if (key.length === 0) return;
    let w = web.get(key);
    if (w === undefined) {
      w = { url: raw, count: 0, last: 0 };
      web.set(key, w);
    }
    if (counts) w.count++;
    w.last = turn;
    // keep the shortest spelling that still carries the scheme: it is the one without tracking parameters
    if (raw.length < w.url.length) w.url = raw;
  };

  for (const turn of turns) {
    const seen = new Set<string>();
    const prose = [...turn.asks, ...turn.notes, ...turn.answer];
    for (const a of prose) identifiers(a.text, seen);

    for (const call of turn.calls) {
      order++;
      const op = opOf(call.name, call.input);
      const named = inputPaths(call.input);
      const command = inputCommand(call.name, call.input);
      // Names come from the values a tool was called with, never from its parameter names,
      // and from a todo list's items, never from its status words (`in_progress`).
      const todo = checklistOf(call.input);
      if (todo !== undefined) identifiers(todo, seen);
      else for (const v of inputStrings(call.input)) identifiers(v, seen);

      for (const p of named) {
        const f = touch(p);
        if (op === 'edit') f.edit++;
        else if (op === 'write') f.write++;
        else if (op === 'search') f.search++;
        else if (op === 'run') f.run++;
        else f.read++;
        f.last = turn.n;
        if (op === 'edit' || op === 'write') {
          f.lastChange = turn.n;
          definedNames(call.input, f.symbols);
        }
      }

      if (isObj(call.input)) {
        const cwd = call.input.cwd ?? call.input.workdir ?? call.input.working_directory;
        if (typeof cwd === 'string') dirOf(cwd, turn.n);
      }
      if (command !== undefined) {
        const cd = CD_RE.exec(command);
        if (cd !== null) dirOf(cd[1] ?? cd[2] ?? cd[3] ?? '', turn.n);
        const head = commandHead(command);
        if (head.length > 0) {
          let c = commands.get(head);
          if (c === undefined) {
            c = { head, count: 0, failed: 0, last: 0, example: '' };
            commands.set(head, c);
          }
          c.count++;
          if (call.error) c.failed++;
          c.last = turn.n;
          c.example = command;
        }
        // A file the command changes counts as changed, not only as used.
        const changed = new Map<string, ChangeOp>();
        for (const ch of shellEffect(command).changes) if (ch.path !== '*') changed.set(ch.path, ch.op);
        for (const p of commandPaths(command)) {
          if (changed.has(p)) continue;
          const f = touch(p);
          f.run++;
          f.last = turn.n;
        }
        for (const [p, how] of changed) {
          const f = touch(p);
          if (how === 'remove') f.run++;
          else if (how === 'write' || how === 'capture') f.write++;
          else f.edit++;
          f.last = turn.n;
          if (how !== 'remove') f.lastChange = turn.n;
        }
      }

      if (call.text.indexOf('://') !== -1) {
        for (const v of inputStrings(call.input)) for (const u of rawUrls(v)) webOf(u, turn.n, true);
      }

      const target = named[0] ?? (command !== undefined ? commandHead(command) : '');
      const key = call.name + '\u0000' + target;
      const line = call.error ? errorLine(call.rText) : '';
      // A failure that printed nothing (a search with no match) is not an error to keep.
      if (call.error && line.length > 0) {
        const ekey = call.name + '\u0000' + line.replace(/\d+/g, '#');
        const prev = errors.get(ekey);
        errors.delete(ekey);
        errors.set(ekey, {
          turn: turn.n,
          msg: call.rMsg,
          block: call.rBlock,
          tool: call.name,
          target,
          line,
          count: (prev?.count ?? 0) + 1,
          resolved: false,
        });
        errorOrder.set(ekey, order);
      } else if (call.rMsg !== -1) okTargets.set(key, order);

      if (stateTools.test(call.name)) {
        const s = stateText(call.input);
        const prev = state.get(call.name);
        if (s.full) {
          state.delete(call.name);
          state.set(call.name, { tool: call.name, turn: turn.n, msg: call.msg, block: call.block, text: s.text, later: 0 });
        } else if (prev !== undefined) prev.later++;
      }
    }

    // Files and addresses the person and the assistant named in their own words.
    for (const a of prose) {
      const t = a.text.length > 20000 ? a.text.slice(0, 20000) : a.text;
      if (t.indexOf('.') === -1) continue;
      for (const p of findPaths(t)) say(p, turn.n);
      for (const b of bareFiles(t)) say(b, turn.n);
      for (const u of rawUrls(t)) webOf(u, turn.n, false);
    }

    const w = recency(turn.n, lastTurn, 6);
    for (const id of seen) termScore.set(id, (termScore.get(id) ?? 0) + w);
  }

  const errorList: ErrorEntry[] = [];
  for (const [ekey, e] of errors) {
    const at = errorOrder.get(ekey) ?? 0;
    const ok = okTargets.get(e.tool + '\u0000' + e.target);
    e.resolved = ok !== undefined && ok > at;
    errorList.push(e);
  }
  errorList.sort((a, b) => Number(a.resolved) - Number(b.resolved) || b.turn - a.turn || b.msg - a.msg);

  const termList = [...termScore.entries()];
  termList.sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));

  const fileList = mergeSpellings([...files.values()]);
  const commandList = [...commands.values()].sort((a, b) => b.last - a.last || b.count - a.count || (a.head < b.head ? -1 : 1));
  const webList = [...web.values()].sort((a, b) => b.last - a.last || b.count - a.count || (a.url < b.url ? -1 : 1));
  const stateList = [...state.values()].sort((a, b) => b.turn - a.turn || b.msg - a.msg);

  const dirList = [...dirs.values()].sort((a, b) => b.count - a.count || b.last - a.last || (a.dir < b.dir ? -1 : 1));

  return {
    files: fileList,
    commands: commandList,
    dirs: dirList,
    web: webList,
    errors: errorList,
    state: stateList,
    terms: termList.map((t) => t[0]),
    lastTurn,
  };
}
