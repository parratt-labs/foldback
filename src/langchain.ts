/**
 * foldback for LangChain.js agents (langchain 1.x), as middleware.
 *
 *   const agent = createAgent({ model, tools, middleware: [foldback({ window: 200_000 })] });
 *
 * Before every model call the model is sent the folded messages, with the
 * brief in front of the newest one. The agent's state, and whatever your
 * checkpointer saves, keep every message. The middleware also adds the recall
 * tool, which reads back from that state.
 */
import { AIMessage, HumanMessage, SystemMessage, ToolMessage, createMiddleware, tool } from 'langchain';
import type { AgentMiddleware, BaseMessage } from 'langchain';
import { fold } from './fold.js';
import type { FoldOptions } from './fold.js';
import { isObj } from './normalize.js';
import { DESCRIPTION, SCHEMA, recall } from './recall.js';
import type { RecallRequest } from './types.js';

export type LangChainFoldOptions = Omit<FoldOptions, 'format' | 'briefPlacement'>;

type Obj = Record<string, unknown>;
type Call = { id?: string; name: string; args?: Record<string, unknown>; type?: string };

const chats = new WeakMap<object, Obj>();
const kind = (m: BaseMessage): string => String((m as unknown as Obj).type ?? '');

/** Text of a message's content: the string, or its text parts. */
function textOf(content: unknown): string {
  if (typeof content === 'string') return content;
  if (!Array.isArray(content)) return '';
  return content
    .map((p: unknown) => (typeof p === 'string' ? p : isObj(p) && typeof p.text === 'string' ? p.text : ''))
    .filter((s) => s.length > 0)
    .join('\n');
}

/** A LangChain message as an OpenAI Chat Completions message, which is what foldback reads. */
function toChat(m: BaseMessage): Obj {
  const hit = chats.get(m);
  if (hit !== undefined) return hit;
  const o = m as unknown as Obj;
  let out: Obj;
  switch (kind(m)) {
    case 'ai': {
      const calls = (Array.isArray(o.tool_calls) ? o.tool_calls : []) as Call[];
      // Anthropic models keep their tool calls in the content too; tool_calls holds the same.
      const content = Array.isArray(o.content)
        ? o.content.filter((p: unknown) => !(isObj(p) && (p.type === 'tool_use' || p.type === 'tool_call' || p.type === 'function_call')))
        : o.content;
      out = { role: 'assistant', content };
      if (calls.length > 0) {
        out.tool_calls = calls.map((c) => ({
          id: c.id,
          type: 'function',
          function: { name: c.name, arguments: JSON.stringify(c.args ?? {}) },
        }));
      }
      break;
    }
    case 'tool':
      out = { role: 'tool', tool_call_id: o.tool_call_id, content: textOf(o.content) };
      break;
    case 'system':
    case 'developer':
      out = { role: 'system', content: o.content };
      break;
    default:
      out = { role: 'user', content: o.content };
  }
  chats.set(m, out);
  return out;
}

const parseArgs = (s: unknown): Record<string, unknown> | undefined => {
  if (typeof s !== 'string') return undefined;
  try {
    const v: unknown = JSON.parse(s);
    return isObj(v) ? v : undefined;
  } catch {
    return undefined;
  }
};

/** A message to send back to LangChain: the original where nothing changed, a new one where foldback changed it. */
function back(sent: unknown, source: number, originals: readonly BaseMessage[]): BaseMessage {
  const orig = source >= 0 ? originals[source] : undefined;
  if (orig !== undefined && sent === toChat(orig)) return orig;
  const v = (isObj(sent) ? sent : {}) as Obj;
  const content = (v.content ?? '') as string;
  if (orig === undefined) return new HumanMessage({ content });
  const o = orig as unknown as Obj;
  const id = typeof o.id === 'string' ? o.id : undefined;
  switch (kind(orig)) {
    case 'tool':
      return new ToolMessage({
        content,
        tool_call_id: String(o.tool_call_id ?? ''),
        name: typeof o.name === 'string' ? o.name : undefined,
        status: o.status === 'error' ? 'error' : o.status === 'success' ? 'success' : undefined,
        id,
      });
    case 'ai': {
      const calls = (Array.isArray(o.tool_calls) ? o.tool_calls : []) as Call[];
      const shrunk = Array.isArray(v.tool_calls) ? (v.tool_calls as Obj[]) : [];
      return new AIMessage({
        content,
        id,
        additional_kwargs: isObj(o.additional_kwargs) ? o.additional_kwargs : undefined,
        response_metadata: isObj(o.response_metadata) ? o.response_metadata : undefined,
        tool_calls: calls.map((c, k) => {
          const f = shrunk[k]?.function;
          const args = isObj(f) ? parseArgs(f.arguments) : undefined;
          return { ...c, args: args ?? c.args ?? {}, type: 'tool_call' as const };
        }),
      });
    }
    case 'system':
    case 'developer':
      return new SystemMessage({ content, id });
    default:
      return new HumanMessage({ content, id });
  }
}

/** The middleware. Make one per agent; it keeps nothing between calls. */
export function foldback(options: LangChainFoldOptions = {}): AgentMiddleware {
  const name = options.recallToolName === undefined ? 'recall' : options.recallToolName;
  const recallTool = tool(
    async (input: RecallRequest, runtime: { state?: unknown }): Promise<string> => {
      const state = runtime?.state;
      const messages = isObj(state) && Array.isArray(state.messages) ? (state.messages as BaseMessage[]) : [];
      if (messages.length === 0) return 'Nothing to recall.';
      return recall({ v: 1, format: 'openai', messages: messages.map(toChat) }, input, { humanText: options.humanText });
    },
    { name: name === false ? 'recall' : name, description: DESCRIPTION, schema: SCHEMA as unknown as Record<string, unknown> },
  );

  return createMiddleware({
    name: 'foldback',
    tools: name === false ? [] : [recallTool],
    wrapModelCall: async (request, handler) => {
      const originals = request.messages as BaseMessage[];
      const r = fold(originals.map(toChat), { ...options, format: 'openai' });
      if (!r.compacted) return handler(request);
      const messages = r.messages.map((m, i) => back(m, r.sources[i]!, originals));
      return handler({ ...request, messages });
    },
  }) as unknown as AgentMiddleware;
}
