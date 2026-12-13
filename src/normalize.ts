import type { Block, Format, Msg } from './types.js';

type Obj = Record<string, unknown>;

export const isObj = (v: unknown): v is Obj =>
  typeof v === 'object' && v !== null && !Array.isArray(v);

const CALL_TYPES = new Set(['tool_use', 'server_tool_use', 'mcp_tool_use']);
const MEDIA_TYPES = new Set([
  'image',
  'image_url',
  'input_image',
  'input_audio',
  'audio',
  'document',
  'file',
  'input_file',
]);
const isResultType = (t: unknown): boolean =>
  typeof t === 'string' && (t === 'tool_result' || t.endsWith('_tool_result'));

export function safeJson(v: unknown): string {
  if (typeof v === 'string') return v;
  try {
    return JSON.stringify(v) ?? '';
  } catch {
    return '';
  }
}

const RESPONSES_ITEMS = new Set([
  'message',
  'reasoning',
  'item_reference',
  'compaction',
  'unknown',
  'mcp_list_tools',
  'mcp_approval_request',
  'mcp_approval_response',
  'tool_search_output',
]);
/** A top-level item type of the OpenAI Responses API or the OpenAI Agents SDK. */
export const isResponsesItem = (t: unknown): t is string =>
  typeof t === 'string' &&
  (RESPONSES_ITEMS.has(t) || t.endsWith('_call') || t.endsWith('_call_output') || t.endsWith('_call_result'));
const RESPONSES_PARTS = new Set(['input_text', 'output_text', 'input_image', 'input_file', 'summary_text']);
const AI_SDK_PARTS = new Set([
  'tool-call',
  'tool-result',
  'reasoning',
  'reasoning-file',
  'tool-approval-request',
  'tool-approval-response',
]);

/**
 * Guess the shape of a message array. A plain text chat is valid in all of
 * them, so the answer does not matter there.
 */
export function detectFormat(messages: readonly unknown[]): Format {
  let openai = false;
  let anthropic = false;
  let responses = false;
  for (const m of messages) {
    if (!isObj(m)) continue;
    // Anthropic's own response objects also say type: 'message', so that one alone decides nothing.
    if (m.type === 'message') responses = true;
    else if (isResponsesItem(m.type)) return 'responses';
    const role = m.role;
    if (Array.isArray(m.content)) {
      for (const b of m.content) {
        if (!isObj(b)) continue;
        const t = b.type;
        if (typeof t !== 'string') continue;
        if (AI_SDK_PARTS.has(t) || (t === 'image' && 'image' in b) || (t === 'file' && 'mediaType' in b)) return 'ai-sdk';
        if (RESPONSES_PARTS.has(t)) return 'responses';
        if (CALL_TYPES.has(t) || isResultType(t) || t === 'thinking' || t === 'redacted_thinking') anthropic = true;
        else if (t === 'image_url' || t === 'input_audio') openai = true;
      }
    }
    if (role === 'tool' || role === 'function' || Array.isArray(m.tool_calls) || isObj(m.function_call)) openai = true;
  }
  if (anthropic) return 'anthropic';
  if (openai) return 'openai';
  if (responses) return 'responses';
  for (const m of messages) if (isObj(m) && m.role === 'developer') return 'openai';
  return 'anthropic';
}

/** Flatten any content value (string, block array, nested tool result) to plain text. */
export function textOf(content: unknown): string {
  if (typeof content === 'string') return content;
  if (content == null) return '';
  if (Array.isArray(content)) {
    const parts: string[] = [];
    for (const b of content) {
      if (typeof b === 'string') parts.push(b);
      else if (isObj(b)) {
        if (typeof b.text === 'string') parts.push(b.text);
        else if (typeof b.type === 'string' && MEDIA_TYPES.has(b.type)) parts.push(`[${b.type}]`);
        else if ('content' in b) parts.push(textOf(b.content));
        else parts.push(safeJson(b));
      }
    }
    return parts.join('\n');
  }
  if (isObj(content)) {
    if (typeof content.text === 'string') return content.text;
    return safeJson(content);
  }
  return String(content);
}

const ERROR_HEAD =
  /^\s*(?:error\b|err!|fatal\b|traceback \(most recent call last\)|exception\b|panic:|command not found|permission denied|\[?stderr\]?:?\s*\S)/i;
const EXIT_CODE = /\b(?:exit(?:ed with)? (?:code|status)|returncode|exit_code)\s*[:=]?\s*(-?\d+)/i;

const EXIT_OPEN =
  /^\s*(?:<(returncode|exit_?code|exit_?status)>\s*(-?\d+)\s*<\/\1>|(?:exit(?:ed with)? (?:code|status)|returncode|exit_code)\s*[:=]?\s*(-?\d+))/i;

/** The exit code a tool result opens with, when its harness wrote one there. */
export function statedExit(text: string): number | undefined {
  const m = EXIT_OPEN.exec(text.length > 200 ? text.slice(0, 200) : text);
  if (m === null) return undefined;
  const code = Number(m[2] ?? m[3]);
  return Number.isFinite(code) ? code : undefined;
}

const EXIT_TAG = /^\s*<(returncode|exit_?code|exit_?status)>\s*-?\d+\s*<\/\1>[ \t]*\n?/i;
const WRAP_OPEN = /^\s*<(output|stdout|result)>[ \t]*\n?/i;
const WRAP_CLOSE = /\n?[ \t]*<\/(?:output|stdout|result)>\s*$/i;

/** A tool result without the tags a harness wrapped around the output (`<returncode>0</returncode><output>…</output>`). */
export function unwrapResult(text: string): string {
  if (text.length === 0 || text.trimStart().charCodeAt(0) !== 60) return text;
  let s = text.replace(EXIT_TAG, '');
  if (WRAP_OPEN.test(s)) s = s.replace(WRAP_OPEN, '').replace(WRAP_CLOSE, '');
  return s;
}

/** Used only where the wire format has no error flag (OpenAI tool messages). */
export function looksLikeError(text: string): boolean {
  const head = text.slice(0, 400);
  if (ERROR_HEAD.test(head)) return true;
  const m = EXIT_CODE.exec(head) ?? EXIT_CODE.exec(text.slice(-400));
  return m !== null && m[1] !== '0';
}

function pushContent(blocks: Block[], content: unknown): void {
  if (typeof content === 'string') {
    if (content.length > 0) blocks.push({ kind: 'text', text: content });
    return;
  }
  if (!Array.isArray(content)) {
    if (isObj(content) && typeof content.text === 'string') {
      blocks.push({ kind: 'text', text: content.text });
    }
    return;
  }
  for (const b of content) {
    if (typeof b === 'string') {
      blocks.push({ kind: 'text', text: b });
      continue;
    }
    if (!isObj(b)) {
      blocks.push({ kind: 'other', text: '' });
      continue;
    }
    const t = typeof b.type === 'string' ? b.type : '';
    if (t === 'text' || t === 'input_text' || t === 'output_text') {
      blocks.push({ kind: 'text', text: typeof b.text === 'string' ? b.text : '' });
    } else if (t === 'refusal') {
      blocks.push({ kind: 'text', text: typeof b.refusal === 'string' ? b.refusal : '' });
    } else if (t === 'thinking') {
      blocks.push({ kind: 'thinking', text: typeof b.thinking === 'string' ? b.thinking : '' });
    } else if (t === 'redacted_thinking') {
      blocks.push({ kind: 'thinking', text: '' });
    } else if (CALL_TYPES.has(t)) {
      blocks.push({
        kind: 'call',
        text: safeJson(b.input),
        name: typeof b.name === 'string' ? b.name : 'tool',
        input: b.input,
        id: typeof b.id === 'string' ? b.id : undefined,
      });
    } else if (isResultType(t)) {
      blocks.push({
        kind: 'result',
        text: textOf(b.content),
        id: typeof b.tool_use_id === 'string' ? b.tool_use_id : undefined,
        error: b.is_error === true,
      });
    } else if (MEDIA_TYPES.has(t)) {
      blocks.push({ kind: 'media', text: `[${t}]` });
    } else {
      blocks.push({ kind: 'other', text: '' });
    }
  }
}

function parseArgs(raw: unknown): unknown {
  if (typeof raw !== 'string') return raw;
  try {
    return JSON.parse(raw);
  } catch {
    return raw;
  }
}

const str = (v: unknown): string | undefined => (typeof v === 'string' && v.length > 0 ? v : undefined);

function roleOf(r: unknown): Msg['role'] {
  if (r === 'assistant') return 'assistant';
  if (r === 'system' || r === 'developer') return 'system';
  if (r === 'tool' || r === 'function') return 'tool';
  return 'user';
}

/** Text of a tool output in the Responses API or the Agents SDK: a string, a part, a list of parts, or shell output. */
function outputText(output: unknown): string {
  if (typeof output === 'string') return output;
  if (output == null) return '';
  if (Array.isArray(output)) {
    const parts: string[] = [];
    for (const o of output) {
      if (isObj(o) && (typeof o.stdout === 'string' || typeof o.stderr === 'string')) {
        if (typeof o.stdout === 'string' && o.stdout.length > 0) parts.push(o.stdout);
        if (typeof o.stderr === 'string' && o.stderr.length > 0) parts.push(o.stderr);
      } else {
        parts.push(outputText(o));
      }
    }
    return parts.join('\n');
  }
  if (isObj(output)) {
    if (typeof output.text === 'string') return output.text;
    if (typeof output.logs === 'string') return output.logs;
    const t = output.type;
    if (typeof t === 'string' && (MEDIA_TYPES.has(t) || t === 'computer_screenshot')) return `[${t}]`;
    return textOf(output);
  }
  return String(output);
}

/** The input of a Responses tool call item, shaped so the digest can read commands and paths from it. */
function callInput(t: string, m: Record<string, unknown>): unknown {
  const action = isObj(m.action) ? m.action : undefined;
  switch (t) {
    case 'function_call':
    case 'hosted_tool_call':
    case 'mcp_call':
    case 'tool_search_call':
      return parseArgs(m.arguments) ?? {};
    case 'custom_tool_call':
      return m.input;
    case 'shell_call': {
      const cmds = action !== undefined && Array.isArray(action.commands) ? action.commands : [];
      return { command: cmds.filter((c): c is string => typeof c === 'string').join('\n') };
    }
    case 'local_shell_call': {
      const c = action?.command;
      const cmd = Array.isArray(c) ? c.filter((s): s is string => typeof s === 'string').join(' ') : typeof c === 'string' ? c : '';
      return { command: cmd };
    }
    case 'apply_patch_call':
      return m.operation ?? {};
    case 'file_search_call':
      return { queries: m.queries };
    case 'code_interpreter_call':
      return { code: m.code };
    default:
      return action ?? parseArgs(m.arguments) ?? m.input ?? {};
  }
}

function responsesItem(m: Record<string, unknown>, msg: Msg): void {
  const t = typeof m.type === 'string' ? m.type : 'message';
  if (t === 'message') {
    msg.role = roleOf(m.role);
    pushContent(msg.blocks, m.content);
    return;
  }
  msg.role = 'assistant';
  if (t === 'reasoning') {
    const parts: string[] = [];
    for (const key of ['summary', 'content', 'rawContent']) {
      const list = m[key];
      if (!Array.isArray(list)) continue;
      for (const p of list) if (isObj(p) && typeof p.text === 'string') parts.push(p.text);
    }
    msg.blocks.push({ kind: 'thinking', text: parts.join('\n') });
    return;
  }
  const callId = str(m.call_id) ?? str(m.callId);
  if (t.endsWith('_output') || t.endsWith('_result')) {
    msg.role = 'tool';
    msg.blocks.push({
      kind: 'result',
      text: outputText(m.output),
      id: callId ?? (t === 'local_shell_call_output' ? str(m.id) : undefined),
      name: str(m.name),
      error: m.status === 'failed' ? true : undefined,
    });
    return;
  }
  if (t.endsWith('_call')) {
    const input = callInput(t, m);
    const id = callId ?? str(m.id);
    const named = t === 'function_call' || t === 'custom_tool_call' || t === 'hosted_tool_call' || t === 'mcp_call';
    const name = (named ? str(m.name) : undefined) ?? t.slice(0, -'_call'.length);
    msg.blocks.push({ kind: 'call', text: safeJson(input), name, input, id });
    if (t === 'image_generation_call') {
      msg.blocks.push({ kind: 'media', text: '[image_generation]' });
      return;
    }
    // Hosted tools answer inside the call item itself.
    const err = str(m.error);
    const inline =
      err ??
      (t === 'code_interpreter_call'
        ? m.outputs
        : t === 'file_search_call'
          ? m.results
          : t === 'mcp_call' || t === 'hosted_tool_call'
            ? m.output
            : undefined);
    if (inline != null) msg.blocks.push({ kind: 'result', text: outputText(inline), id, error: err !== undefined });
    return;
  }
  msg.blocks.push({ kind: 'other', text: '' });
}

function aiOutputText(o: unknown): string {
  if (!isObj(o) || typeof o.type !== 'string') return textOf(o);
  switch (o.type) {
    case 'text':
    case 'error-text':
      return typeof o.value === 'string' ? o.value : safeJson(o.value);
    case 'json':
    case 'error-json':
      return safeJson(o.value);
    case 'execution-denied':
      return `[execution denied${typeof o.reason === 'string' ? `: ${o.reason}` : ''}]`;
    case 'content':
      if (!Array.isArray(o.value)) return '';
      return o.value
        .map((v: unknown) => (isObj(v) ? (typeof v.text === 'string' ? v.text : `[${String(v.type ?? 'media')}]`) : ''))
        .join('\n');
    default:
      return textOf(o);
  }
}

const aiOutputFailed = (o: unknown): boolean =>
  isObj(o) && (o.type === 'error-text' || o.type === 'error-json' || o.type === 'execution-denied');

/** One Vercel AI SDK model message. Every content part becomes exactly one block. */
function aiSdkMessage(m: Record<string, unknown>, msg: Msg): void {
  msg.role = roleOf(m.role);
  const c = m.content;
  if (typeof c === 'string') {
    if (c.length > 0) msg.blocks.push({ kind: 'text', text: c });
    return;
  }
  if (!Array.isArray(c)) return;
  for (const p of c) {
    if (!isObj(p)) {
      msg.blocks.push({ kind: 'other', text: '' });
      continue;
    }
    const t = p.type;
    if (t === 'text') {
      msg.blocks.push({ kind: 'text', text: typeof p.text === 'string' ? p.text : '' });
    } else if (t === 'reasoning') {
      msg.blocks.push({ kind: 'thinking', text: typeof p.text === 'string' ? p.text : '' });
    } else if (t === 'tool-call') {
      // AI SDK 4 called it args; 5 and later call it input.
      const input = 'input' in p ? p.input : p.args;
      msg.blocks.push({
        kind: 'call',
        text: safeJson(input),
        name: str(p.toolName) ?? 'tool',
        input: parseArgs(input),
        id: str(p.toolCallId),
      });
    } else if (t === 'tool-result') {
      const out = 'output' in p ? p.output : p.result;
      msg.blocks.push({
        kind: 'result',
        text: aiOutputText(out),
        id: str(p.toolCallId),
        name: str(p.toolName),
        error: aiOutputFailed(out),
      });
    } else if (t === 'image' || t === 'file' || t === 'reasoning-file') {
      msg.blocks.push({ kind: 'media', text: `[${t}]` });
    } else {
      msg.blocks.push({ kind: 'other', text: '' });
    }
  }
}

/**
 * Turn a message array in any supported shape into one common shape.
 * Message `i` of the output always describes message `i` of the input.
 */
export function normalize(messages: readonly unknown[], format: Format): Msg[] {
  const out: Msg[] = [];
  const calls = new Map<string, Block>();
  for (let i = 0; i < messages.length; i++) {
    const m = messages[i];
    const msg: Msg = { role: 'user', blocks: [], index: i };
    if (typeof m === 'string') {
      msg.blocks.push({ kind: 'text', text: m });
    } else if (isObj(m) && format === 'responses') {
      responsesItem(m, msg);
    } else if (isObj(m) && format === 'ai-sdk') {
      aiSdkMessage(m, msg);
    } else if (isObj(m)) {
      msg.role = roleOf(m.role);
      if (msg.role === 'tool') {
        msg.blocks.push({
          kind: 'result',
          text: textOf(m.content),
          id: typeof m.tool_call_id === 'string' ? m.tool_call_id : undefined,
          name: typeof m.name === 'string' ? m.name : undefined,
        });
      } else {
        pushContent(msg.blocks, m.content);
        if (typeof m.refusal === 'string' && m.refusal.length > 0) {
          msg.blocks.push({ kind: 'text', text: m.refusal });
        }
        if (Array.isArray(m.tool_calls)) {
          for (const tc of m.tool_calls) {
            if (!isObj(tc)) continue;
            const fn = isObj(tc.function) ? tc.function : isObj(tc.custom) ? tc.custom : tc;
            const rawArgs = fn.arguments ?? fn.input;
            msg.blocks.push({
              kind: 'call',
              text: safeJson(rawArgs),
              name: typeof fn.name === 'string' ? fn.name : 'tool',
              input: parseArgs(rawArgs),
              id: typeof tc.id === 'string' ? tc.id : undefined,
            });
          }
        }
        if (isObj(m.function_call)) {
          const fc = m.function_call;
          msg.blocks.push({
            kind: 'call',
            text: safeJson(fc.arguments),
            name: typeof fc.name === 'string' ? fc.name : 'tool',
            input: parseArgs(fc.arguments),
          });
        }
      }
    }
    for (const b of msg.blocks) {
      if (b.kind === 'call') {
        if (b.id) calls.set(b.id, b);
      } else if (b.kind === 'result') {
        const c = b.id ? calls.get(b.id) : undefined;
        if (c) {
          if (b.name === undefined) b.name = c.name;
          b.input = c.input;
        }
        if (b.error === undefined) {
          b.error = format === 'openai' || format === 'responses' ? looksLikeError(b.text) : false;
        }
        // A result that opens by stating a non-zero exit code failed, whatever the flag says.
        if (b.error !== true) {
          const code = statedExit(b.text);
          if (code !== undefined && code !== 0) b.error = true;
        }
      }
    }
    out.push(msg);
  }
  return out;
}

const INJECTED = /<([a-z][a-z0-9]*[-_][a-z0-9_-]*)\b[^>]*>[\s\S]*?<\/\1>/gi;
const INJECTED_SELF_CLOSING = /<[a-z][a-z0-9]*[-_][a-z0-9_-]*\b[^>]*\/>/gi;

/**
 * The part of a user message a person typed. Agent harnesses inject text into
 * user messages wrapped in custom tags (<system-reminder>, <task-notification>,
 * <environment_details>); a tag name with a hyphen or underscore is taken to be one.
 */
export function defaultHumanText(text: string): string {
  if (text.indexOf('<') === -1) return text.trim();
  return text.replace(INJECTED, '').replace(INJECTED_SELF_CLOSING, '').trim();
}
