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

/** Guess the wire format. A plain text chat is valid in both, so the default does not matter there. */
export function detectFormat(messages: readonly unknown[]): Format {
  for (const m of messages) {
    if (!isObj(m)) continue;
    const role = m.role;
    if (role === 'tool' || role === 'function' || role === 'developer') return 'openai';
    if (Array.isArray(m.tool_calls) || isObj(m.function_call)) return 'openai';
    if (Array.isArray(m.content)) {
      for (const b of m.content) {
        if (!isObj(b)) continue;
        const t = b.type;
        if (typeof t !== 'string') continue;
        if (CALL_TYPES.has(t) || isResultType(t) || t === 'thinking' || t === 'redacted_thinking') {
          return 'anthropic';
        }
        if (t === 'image_url' || t === 'input_audio' || t === 'refusal') return 'openai';
      }
    }
  }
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

/**
 * Turn a message array in either wire format into one common shape.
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
    } else if (isObj(m)) {
      const r = m.role;
      msg.role =
        r === 'assistant'
          ? 'assistant'
          : r === 'system' || r === 'developer'
            ? 'system'
            : r === 'tool' || r === 'function'
              ? 'tool'
              : 'user';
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
        if (b.error === undefined) b.error = format === 'openai' ? looksLikeError(b.text) : false;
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
