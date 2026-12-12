/**
 * foldback for the Vercel AI SDK. Tested on versions 5, 6 and 7.
 *
 *   const fb = foldback({ window: 200_000 });
 *   streamText({ model, messages, tools: { ...tools, recall: fb.recall }, prepareStep: fb.prepareStep });
 *
 * `prepareStep` runs before every model call. It sends the model the folded
 * messages, with the brief in front of the newest one. Your own message list
 * and `response.messages` are left whole.
 */
import { jsonSchema, tool } from 'ai';
import type { ModelMessage, Tool } from 'ai';
import { fold } from './fold.js';
import type { FoldOptions } from './fold.js';
import { DESCRIPTION, SCHEMA, recall } from './recall.js';
import type { Archive, RecallRequest } from './types.js';

export type AiSdkFoldOptions = Omit<FoldOptions, 'format' | 'briefPlacement'>;

export interface AiSdkFoldback {
  /** Pass as `prepareStep` to `generateText`, `streamText` or an Agent. */
  prepareStep: (step: { messages: ModelMessage[] }) => { messages: ModelMessage[] } | undefined;
  /** The recall tool. Add it to `tools` as `recall`, or under the name you gave `recallToolName`. */
  recall: Tool<RecallRequest, string>;
}

/** The folded messages one step sent, the history they stand for, and its archive. */
interface Sent {
  view: readonly unknown[];
  full: readonly unknown[];
  archive: Archive;
}

const isPrefix = (a: readonly unknown[], b: readonly unknown[]): boolean => {
  if (a.length > b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
};

export function foldback(options: AiSdkFoldOptions = {}): AiSdkFoldback {
  // Keyed by the digest message a step sent: the SDK hands those same objects back.
  const sent = new WeakMap<object, Sent>();
  const find = (messages: readonly unknown[]): Sent | undefined => {
    for (const m of messages) {
      if (typeof m !== 'object' || m === null) continue;
      const s = sent.get(m);
      if (s !== undefined) return s;
    }
    return undefined;
  };

  const prepareStep = ({ messages }: { messages: ModelMessage[] }): { messages: ModelMessage[] } | undefined => {
    // After the first step the SDK passes back the folded messages plus what is new:
    // swap the folded part back for the history it stands for.
    const s = find(messages);
    const full = s !== undefined && isPrefix(s.view, messages) ? s.full.concat(messages.slice(s.view.length)) : messages.slice();
    const r = fold(full, { ...options, format: 'ai-sdk' });
    if (!r.compacted) return undefined;
    // A digest object of this call's own: conversations that share their first
    // messages share a fold, and must never share what recall reads.
    const at = r.sources.indexOf(-1);
    const digest = { ...(r.messages[at] as object) };
    const view = r.messages.slice();
    view[at] = digest;
    sent.set(digest, { view, full, archive: r.archive });
    return { messages: view as ModelMessage[] };
  };

  const recallTool = tool({
    description: DESCRIPTION,
    inputSchema: jsonSchema<RecallRequest>(SCHEMA as unknown as Parameters<typeof jsonSchema>[0]),
    execute: async (input: RecallRequest, { messages }: { messages: ModelMessage[] }): Promise<string> => {
      // AI SDK 7 hands a tool the messages the step sent, digest and all. Versions 5
      // and 6 hand it the whole history instead: fold that (the same fold, cached)
      // to know whether anything was folded away.
      let archive = find(messages)?.archive;
      if (archive === undefined) {
        const r = fold(messages, { ...options, format: 'ai-sdk' });
        if (r.compacted) archive = r.archive;
      }
      if (archive === undefined) return 'Nothing has been folded away in this conversation yet, so there is nothing to recall.';
      return recall(archive, input, { humanText: options.humanText });
    },
  }) as Tool<RecallRequest, string>;

  return { prepareStep, recall: recallTool };
}
