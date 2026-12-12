/**
 * Reads Claude Code session transcripts (the .jsonl files under
 * ~/.claude/projects) into Anthropic-format messages that `compact` accepts.
 */

type Obj = Record<string, unknown>;
const isObj = (v: unknown): v is Obj => typeof v === 'object' && v !== null && !Array.isArray(v);

export interface ClaudeCodeMessage {
  role: 'user' | 'assistant';
  content: string | unknown[];
}

const wrap = (text: string): string =>
  text.trimStart().startsWith('<') ? text : `<system-reminder>\n${text}\n</system-reminder>`;

/** Notes the app writes into the user's side of the chat when they press stop. */
const INTERRUPT = /^\[Request interrupted by user[^\]]*\]\s*$/;
const typed = (text: string, meta: boolean): string =>
  meta ? wrap(text) : INTERRUPT.test(text) ? `<user-interrupt>${text}</user-interrupt>` : text;

/**
 * Convert transcript records (one parsed JSONL line each) to messages.
 *
 * Sub-agent records and summaries written by Claude Code's own compaction are
 * left out: the transcript still holds the original messages those summaries
 * replaced, so the output is the full history. Text the harness injected is
 * wrapped in <system-reminder> tags so it is not mistaken for something typed.
 */
export function fromClaudeCode(records: readonly unknown[]): ClaudeCodeMessage[] {
  const out: ClaudeCodeMessage[] = [];
  let lastAssistantId: unknown;
  for (const r of records) {
    if (!isObj(r) || r.isSidechain === true) continue;
    if (r.type === 'attachment') {
      const a = r.attachment;
      if (isObj(a) && a.type === 'queued_command' && typeof a.prompt === 'string' && a.prompt.length > 0) {
        out.push({ role: 'user', content: a.prompt });
        lastAssistantId = undefined;
      }
      continue;
    }
    if (r.type !== 'user' && r.type !== 'assistant') continue;
    const m = r.message;
    if (!isObj(m)) continue;
    if (r.type === 'assistant') {
      const all = Array.isArray(m.content)
        ? m.content
        : typeof m.content === 'string' && m.content.length > 0
          ? [{ type: 'text', text: m.content }]
          : [];
      // The filler the model writes when a turn needs no reply says nothing about the work.
      const blocks = all.filter(
        (b: unknown) => !(isObj(b) && b.type === 'text' && typeof b.text === 'string' && b.text.trim() === 'No response requested.'),
      );
      if (blocks.length === 0) continue;
      const prev = out[out.length - 1];
      if (m.id !== undefined && m.id === lastAssistantId && prev !== undefined && prev.role === 'assistant') {
        (prev.content as unknown[]).push(...blocks);
      } else {
        out.push({ role: 'assistant', content: [...blocks] });
      }
      lastAssistantId = m.id;
      continue;
    }
    if (r.isCompactSummary === true) continue;
    lastAssistantId = undefined;
    const meta = r.isMeta === true;
    const c = m.content;
    if (typeof c === 'string') {
      if (c.length > 0) out.push({ role: 'user', content: typed(c, meta) });
      continue;
    }
    if (!Array.isArray(c) || c.length === 0) continue;
    const blocks = c.map((b: unknown) =>
      isObj(b) && b.type === 'text' && typeof b.text === 'string' ? { ...b, text: typed(b.text, meta) } : b,
    );
    const onlyResults = blocks.every((b: unknown) => isObj(b) && b.type === 'tool_result');
    const prev = out[out.length - 1];
    if (
      onlyResults &&
      prev !== undefined &&
      prev.role === 'user' &&
      Array.isArray(prev.content) &&
      prev.content.every((b: unknown) => isObj(b) && b.type === 'tool_result')
    ) {
      prev.content.push(...blocks);
    } else {
      out.push({ role: 'user', content: [...blocks] });
    }
  }
  return out;
}

/** Parse the text of a transcript file and convert it. Lines that are not valid JSON are skipped. */
export function parseClaudeCode(jsonl: string): ClaudeCodeMessage[] {
  const records: unknown[] = [];
  let start = 0;
  while (start < jsonl.length) {
    let end = jsonl.indexOf('\n', start);
    if (end === -1) end = jsonl.length;
    if (end > start) {
      const line = jsonl.slice(start, end);
      // Only conversation records matter; skipping the rest unparsed keeps this fast on large files.
      if (line.indexOf('"message"') !== -1 || line.indexOf('"queued_command"') !== -1) {
        try {
          records.push(JSON.parse(line));
        } catch {
          // skip
        }
      }
    }
    start = end + 1;
  }
  return fromClaudeCode(records);
}
