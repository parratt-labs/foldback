/** The synthetic OpenAI Chat Completions conversations from helpers.ts, in the other shapes foldback reads. */

type Obj = Record<string, unknown>;

interface Call {
  id: string;
  function: { name: string; arguments: string };
}

/** OpenAI Responses API input items, snake_case. */
export function toResponses(chat: readonly Obj[]): Obj[] {
  const out: Obj[] = [];
  for (const m of chat) {
    if (m.role === 'system') out.push({ role: 'developer', content: m.content });
    else if (m.role === 'user') out.push({ role: 'user', content: [{ type: 'input_text', text: m.content }] });
    else if (m.role === 'tool') out.push({ type: 'function_call_output', call_id: m.tool_call_id, output: m.content });
    else if (m.role === 'assistant') {
      if (typeof m.content === 'string') {
        out.push({ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: m.content }] });
      }
      for (const c of (m.tool_calls ?? []) as Call[]) {
        out.push({ type: 'reasoning', summary: [{ type: 'summary_text', text: `Calling ${c.function.name} next.` }] });
        out.push({ type: 'function_call', call_id: c.id, name: c.function.name, arguments: c.function.arguments });
      }
    }
  }
  return out;
}

/** OpenAI Agents SDK items, camelCase. */
export function toAgents(chat: readonly Obj[]): Obj[] {
  const out: Obj[] = [];
  const names = new Map<string, string>();
  for (const m of chat) {
    if (m.role === 'system') continue;
    if (m.role === 'user') out.push({ role: 'user', content: m.content });
    else if (m.role === 'tool') {
      const id = String(m.tool_call_id);
      out.push({ type: 'function_call_result', callId: id, name: names.get(id) ?? 'tool', status: 'completed', output: { type: 'text', text: m.content } });
    } else if (m.role === 'assistant') {
      if (typeof m.content === 'string') {
        out.push({ type: 'message', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: m.content }] });
      }
      for (const c of (m.tool_calls ?? []) as Call[]) {
        names.set(c.id, c.function.name);
        out.push({ type: 'function_call', callId: c.id, name: c.function.name, arguments: c.function.arguments, status: 'completed' });
      }
    }
  }
  return out;
}

/** Vercel AI SDK model messages. */
export function toAiSdk(chat: readonly Obj[]): Obj[] {
  const out: Obj[] = [];
  const names = new Map<string, string>();
  for (const m of chat) {
    if (m.role === 'system' || m.role === 'user') out.push({ role: m.role, content: m.content });
    else if (m.role === 'tool') {
      const id = String(m.tool_call_id);
      out.push({ role: 'tool', content: [{ type: 'tool-result', toolCallId: id, toolName: names.get(id) ?? 'tool', output: { type: 'text', value: m.content } }] });
    } else if (m.role === 'assistant') {
      const parts: Obj[] = [];
      if (typeof m.content === 'string') parts.push({ type: 'text', text: m.content });
      for (const c of (m.tool_calls ?? []) as Call[]) {
        names.set(c.id, c.function.name);
        parts.push({ type: 'tool-call', toolCallId: c.id, toolName: c.function.name, input: JSON.parse(c.function.arguments) });
      }
      out.push({ role: 'assistant', content: parts });
    }
  }
  return out;
}

/** Every tool result in `items` has its call before it. Works for all three shapes above. */
export function unpaired(items: readonly unknown[]): string[] {
  const calls = new Set<string>();
  const bad: string[] = [];
  for (const it of items) {
    if (typeof it !== 'object' || it === null) continue;
    const o = it as Obj;
    if (o.type === 'function_call') calls.add(String(o.call_id ?? o.callId));
    if (o.type === 'function_call_output' || o.type === 'function_call_result') {
      const id = String(o.call_id ?? o.callId);
      if (!calls.has(id)) bad.push(id);
    }
    if (Array.isArray(o.content)) {
      for (const p of o.content as Obj[]) {
        if (p.type === 'tool-call') calls.add(String(p.toolCallId));
        if (p.type === 'tool-result' && !calls.has(String(p.toolCallId))) bad.push(String(p.toolCallId));
      }
    }
  }
  return bad;
}
