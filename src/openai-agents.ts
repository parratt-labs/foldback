/**
 * foldback for the OpenAI Agents SDK for JavaScript (@openai/agents).
 *
 *   const fb = foldback({ window: 400_000 });
 *   const agent = new Agent({ name, instructions, tools: [...tools, fb.recall] });
 *   const result = await fb.run(agent, input, { session });
 *
 * `fb.run` is the SDK's `run()` with a model input filter that sends the
 * model the folded items, with the brief in an item of its own just before
 * the newest message. Your items are never changed, so a session keeps them
 * as they were. Each run knows its own archive, so one foldback can serve
 * any number of conversations at once.
 *
 * With a session, the SDK saves the run's own input the way the model was
 * sent it. So when the input carries history (anything before its last user
 * message), `fb.run` adds that history to the session first, as it is, and
 * runs with the rest. The session ends up holding what it would without
 * foldback, never a digest in place of the messages it stands for.
 */
import { AsyncLocalStorage } from 'node:async_hooks';
import { run as sdkRun, tool } from '@openai/agents';
import type { AgentInputItem, CallModelInputFilter, FunctionTool, Runner } from '@openai/agents';
import { fold } from './fold.js';
import type { FoldOptions } from './fold.js';
import { isObj } from './normalize.js';
import { DESCRIPTION, SCHEMA, recall } from './recall.js';
import type { Archive, RecallRequest } from './types.js';

export interface OpenAIAgentsFoldOptions extends Omit<FoldOptions, 'format' | 'briefPlacement'> {
  /** The Runner to run with. Default: the SDK's default runner, the one `run()` uses. */
  runner?: Pick<Runner, 'run'>;
}

export interface OpenAIAgentsFoldback {
  /** `run()` from @openai/agents, folding what each model call is sent. Same arguments, same result. */
  run: typeof sdkRun;
  /** The recall tool. Add it to the agent's tools; it answers inside `fb.run`. */
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  recall: FunctionTool<any, any, string>;
  /** The filter alone, for a `callModelInputFilter` you pass yourself. It folds; recall needs `fb.run`. */
  filter: CallModelInputFilter;
}

/** What one run has folded so far. */
interface Turn {
  archive?: Archive;
}

export function foldback(options: OpenAIAgentsFoldOptions = {}): OpenAIAgentsFoldback {
  const { runner, ...foldOptions } = options;
  const name = options.recallToolName === undefined ? 'recall' : options.recallToolName;
  const turns = new AsyncLocalStorage<Turn>();

  const filter = (({ modelData }) => {
    const r = fold(modelData.input, { ...foldOptions, format: 'responses', briefPlacement: 'before' });
    const turn = turns.getStore();
    if (turn !== undefined) turn.archive = r.compacted ? r.archive : undefined;
    if (!r.compacted) return modelData;
    return { ...modelData, input: r.messages as AgentInputItem[] };
  }) as CallModelInputFilter;
  // It never changes an item, so the SDK may hand over the items themselves.
  filter.preserveInputIdentity = true;

  const run = (async (agent: unknown, input: unknown, runOptions?: Record<string, unknown>) => {
    const config = (runner as { config?: { callModelInputFilter?: CallModelInputFilter } } | undefined)?.config;
    const theirs = (runOptions?.callModelInputFilter as CallModelInputFilter | undefined) ?? config?.callModelInputFilter;
    // A filter of your own runs first; foldback folds what it returns.
    const callModelInputFilter: CallModelInputFilter =
      theirs === undefined ? filter : async (args) => filter({ ...args, modelData: await theirs(args) });
    const session = runOptions?.session as { addItems(items: AgentInputItem[]): Promise<void> } | undefined;
    let turn = input;
    if (session !== undefined && Array.isArray(input)) {
      let last = input.length - 1;
      while (last >= 0 && !isUserMessage(input[last])) last--;
      if (last > 0) {
        await session.addItems(input.slice(0, last) as AgentInputItem[]);
        turn = input.slice(last);
      }
    }
    const go = runner !== undefined ? runner.run.bind(runner) : sdkRun;
    return turns.run({}, () => (go as (...a: unknown[]) => unknown)(agent, turn, { ...runOptions, callModelInputFilter }));
  }) as typeof sdkRun;

  const recallTool = tool({
    name: name === false ? 'recall' : name,
    description: DESCRIPTION,
    parameters: { type: 'object', properties: { ...SCHEMA.properties }, required: [], additionalProperties: true },
    strict: false,
    execute: async (input: unknown): Promise<string> => {
      const turn = turns.getStore();
      if (turn === undefined) return 'foldback: recall only works in a run started with fb.run().';
      if (turn.archive === undefined) return 'Nothing has been folded away in this conversation yet, so there is nothing to recall.';
      return recall(turn.archive, (isObj(input) ? input : {}) as RecallRequest, { humanText: options.humanText });
    },
  });

  return { run, recall: recallTool, filter };
}

const isUserMessage = (item: unknown): boolean =>
  isObj(item) && item.role === 'user' && (item.type === undefined || item.type === 'message');
