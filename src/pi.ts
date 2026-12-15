/// <reference types="node" />
/**
 * foldback for pi (https://pi.dev), the coding agent. Install it as a pi package:
 *
 *   pi install npm:foldback
 *
 * From then on, whenever pi compacts a session (on its own, or on /compact),
 * foldback writes the summary: a digest built by rule from the session's
 * original messages, in a fraction of a second, with no model call. pi still
 * decides when to compact and which recent messages it keeps word for word.
 *
 * Every compaction is built from the original messages again, never from an
 * older summary, and the model gets a `foldback_recall` tool that reads back
 * whatever the digest left out. `/foldback off` hands compaction back to pi's own
 * model. If foldback cannot make a digest, pi's own compaction runs as before.
 *
 * Nothing is imported from pi: the few shapes this file reads are described
 * below, and test/pi-real.test.ts runs it inside the real thing.
 */
import { rebrief } from './brief.js';
import { compact } from './compact.js';
import { isObj } from './normalize.js';
import { DESCRIPTION, SCHEMA, recall } from './recall.js';
import { estimateFoldTokens } from './tokens.js';
import type { RecallRequest } from './types.js';

type Obj = Record<string, unknown>;

// ---------- the parts of pi this file uses ----------

/** One entry of a pi session: a message, a compaction, an edit of an earlier entry, and so on. */
export interface PiEntry {
  type: string;
  id: string;
  [key: string]: unknown;
}

export interface PiContext {
  /** False in pi's print and JSON modes, where there is nobody to notify. */
  hasUI?: boolean;
  ui?: { notify(message: string, level?: 'info' | 'warning' | 'error'): void };
  model?: { contextWindow?: number };
  sessionManager: { getBranch(): PiEntry[] };
}

interface BeforeCompact {
  preparation: { firstKeptEntryId: string; tokensBefore: number };
  /** Every entry from the start of the session to where it stands now, oldest first. */
  branchEntries: PiEntry[];
  /** What the person typed after /compact. */
  customInstructions?: string;
}

/** The part of pi's ExtensionAPI this extension uses. */
export interface PiApi {
  on<E>(event: string, handler: (event: E, ctx: PiContext) => unknown): unknown;
  registerTool(tool: Obj): void;
  registerCommand(name: string, options: { description: string; handler: (args: string, ctx: PiContext) => unknown }): void;
}

// ---------- pi's session, as messages foldback reads ----------

const str = (v: unknown): string => (typeof v === 'string' ? v : '');

/** pi content (a string, or text, thinking, image and tool-call blocks) as Anthropic content blocks. */
function blocksOf(content: unknown): Obj[] {
  if (typeof content === 'string') return content.length > 0 ? [{ type: 'text', text: content }] : [];
  if (!Array.isArray(content)) return [];
  const out: Obj[] = [];
  for (const b of content as unknown[]) {
    if (!isObj(b)) continue;
    if (b.type === 'text' && typeof b.text === 'string') out.push({ type: 'text', text: b.text });
    else if (b.type === 'thinking' && typeof b.thinking === 'string') out.push({ type: 'thinking', thinking: b.thinking });
    else if (b.type === 'toolCall') out.push({ type: 'tool_use', id: str(b.id), name: str(b.name), input: isObj(b.arguments) ? b.arguments : {} });
    // the picture itself is not needed to say that there was one
    else if (b.type === 'image') out.push({ type: 'image', source: { type: 'base64', media_type: str(b.mimeType) || 'image/png', data: '' } });
  }
  return out;
}

const textOf = (content: unknown): string =>
  blocksOf(content)
    .map((b) => str(b.text))
    .filter((t) => t.length > 0)
    .join('\n');

/**
 * Text pi put in front of the model that nobody typed, wrapped the way agent
 * harnesses wrap such text. foldback does not take it for a request, and
 * `recall` can still read and search it.
 */
const injected = (kind: string, text: string): Obj => ({
  role: 'user',
  content: `<pi-message type="${kind.replace(/[^A-Za-z0-9_.-]/g, '-')}">\n${text}\n</pi-message>`,
});

/**
 * The original conversation of a pi session branch, as Anthropic messages.
 * `startOf[i]` is how many messages the entries before entry `i` made, which
 * turns "the first entry pi keeps" into "the first message foldback keeps".
 *
 * Compaction summaries are left out: the entries they stood in for are still
 * in the session, and those are what gets folded. An entry that a later edit
 * took out of the model's view is left out too, and one it rewrote is read as
 * rewritten.
 */
export function fromPi(entries: readonly PiEntry[]): { messages: Obj[]; startOf: number[] } {
  // the last edit of an entry is the one in force: null took it out of view, a value replaced its content
  const edits = new Map<string, { content: unknown } | null>();
  for (const e of entries) {
    if (e.type === 'context_edit' && typeof e.targetId === 'string') edits.set(e.targetId, isObj(e.replacement) ? { content: e.replacement.content } : null);
  }

  const messages: Obj[] = [];
  const startOf: number[] = [];
  for (const e of entries) {
    startOf.push(messages.length);
    const edit = edits.get(e.id);
    if (edit === null) continue;

    if (e.type === 'message' && isObj(e.message)) {
      const m = e.message;
      const content = edit !== undefined ? edit.content : m.content;
      if (m.role === 'user') {
        const blocks = blocksOf(content);
        if (blocks.length > 0) messages.push({ role: 'user', content: typeof content === 'string' ? content : blocks });
      } else if (m.role === 'assistant') {
        const blocks = blocksOf(content);
        if (blocks.length > 0) messages.push({ role: 'assistant', content: blocks });
      } else if (m.role === 'toolResult') {
        messages.push({
          role: 'user',
          content: [{ type: 'tool_result', tool_use_id: str(m.toolCallId), content: blocksOf(content), is_error: m.isError === true }],
        });
      } else if (m.role === 'bashExecution') {
        // A command the person ran themselves with "!". With "!!" they kept it from the model, so it is kept from the digest.
        if (m.excludeFromContext === true) continue;
        // The person typed it, so it reads as their turn. The run under it is kept as a command and
        // its output, which is how the digest lists commands and what failed.
        const id = `user-bash-${e.id}`;
        const failed = m.cancelled === true || (typeof m.exitCode === 'number' && m.exitCode !== 0);
        messages.push({ role: 'user', content: `!${str(m.command)}` });
        messages.push({ role: 'assistant', content: [{ type: 'tool_use', id, name: 'bash', input: { command: str(m.command) } }] });
        messages.push({ role: 'user', content: [{ type: 'tool_result', tool_use_id: id, content: str(m.output) || '(no output)', is_error: failed }] });
      } else if (m.role === 'custom') {
        const text = textOf(content);
        if (text.length > 0) messages.push(injected(str(m.customType) || 'custom', text));
      }
      // system messages are pi's own prompt and tool list: it rebuilds those itself
    } else if (e.type === 'custom_message') {
      const text = textOf(edit !== undefined ? edit.content : e.content);
      if (text.length > 0) messages.push(injected(str(e.customType) || 'custom', text));
    } else if (e.type === 'branch_summary' && typeof e.summary === 'string' && e.summary.length > 0) {
      messages.push({ role: 'assistant', content: [{ type: 'text', text: `Summary of a branch this conversation came back from:\n${e.summary}` }] });
    } else if (e.type === 'compaction' && messages.length === 0 && typeof e.summary === 'string' && e.summary.length > 0) {
      // a session that begins with a summary has lost what the summary stood for: the summary is all there is
      messages.push({ role: 'assistant', content: [{ type: 'text', text: `Summary of the earlier conversation:\n${e.summary}` }] });
    }
  }
  return { messages, startOf };
}

// ---------- the extension ----------

/** What foldback leaves on a compaction it wrote, in the entry's `details`. */
interface Mark {
  v: 1;
  /** Messages the digest covers, how long it took to make, and its size with any brief that follows it. */
  messages: number;
  ms: number;
  digestTokens: number;
}

const markOf = (entry: PiEntry | undefined): Mark | undefined => {
  const d = entry !== undefined && isObj(entry.details) ? entry.details.foldback : undefined;
  return isObj(d) && d.v === 1 ? (d as unknown as Mark) : undefined;
};

/**
 * The size of the digest, in tokens. pi keeps its recent messages on top of
 * this. A digest squeezed into a couple of thousand tokens drops too much, so
 * it gets 8% of the model's window, between 3,000 and 16,000 tokens.
 * FOLDBACK_BUDGET sets it outright.
 */
function digestBudget(ctx: PiContext): number {
  const set = Number(process.env.FOLDBACK_BUDGET);
  if (Number.isFinite(set) && set >= 500) return Math.floor(set);
  const window = ctx.model?.contextWindow;
  if (typeof window !== 'number' || !(window > 0)) return 8000;
  return Math.min(16_000, Math.max(3000, Math.round(window * 0.08)));
}

const say = (ctx: PiContext, message: string, level: 'info' | 'warning' = 'info'): void => {
  if (ctx.hasUI === false) return;
  try {
    ctx.ui?.notify(message, level);
  } catch {
    // a notice that cannot be shown is not worth failing over
  }
};

const thousands = (n: number): string => Math.round(n).toLocaleString('en-US');

/**
 * The tool's name carries foldback's own: pi gives a name to the first extension that
 * registers it, and a memory extension may well have a `recall` of its own.
 */
const RECALL = 'foldback_recall';

export default function foldback(pi: PiApi): void {
  let on = true;
  let recallReady = false;

  /** The model gets the recall tool once there is a digest for it to read back from, and not before. */
  const offerRecall = (): void => {
    if (recallReady) return;
    recallReady = true;
    pi.registerTool({
      name: RECALL,
      label: 'Recall (foldback)',
      description: DESCRIPTION,
      promptSnippet: 'Read back earlier parts of this conversation that were folded out of view',
      parameters: SCHEMA,
      execute: (_toolCallId: string, params: RecallRequest, _signal: unknown, _onUpdate: unknown, ctx: PiContext) => {
        // The refs in the digest count the messages that came before the compaction that wrote it,
        // so those are read back the same way they were read then.
        const branch = ctx.sessionManager.getBranch();
        let upTo = branch.length;
        for (let i = branch.length - 1; i >= 0; i--) {
          if (branch[i]!.type === 'compaction') {
            upTo = i;
            break;
          }
        }
        const { messages } = fromPi(branch.slice(0, upTo));
        const text = recall({ v: 1, format: 'anthropic', messages }, params);
        return Promise.resolve({ content: [{ type: 'text', text }], details: {} });
      },
    });
  };

  const offerRecallIfFolded = (ctx: PiContext): void => {
    try {
      if (ctx.sessionManager.getBranch().some((e) => e.type === 'compaction' && markOf(e) !== undefined)) offerRecall();
    } catch {
      // no session to look at yet
    }
  };

  pi.on<BeforeCompact>('session_before_compact', (event, ctx) => {
    if (!on) return undefined;
    try {
      const t0 = performance.now();
      const { preparation, branchEntries } = event;
      const { messages, startOf } = fromPi(branchEntries);
      const at = branchEntries.findIndex((e) => e.id === preparation.firstKeptEntryId);
      // an entry to keep from that is not in the session, or nothing before it: not foldback's to answer
      if (at === -1) return undefined;
      const keepFrom = startOf[at]!;
      if (keepFrom === 0) return undefined;

      const r = compact(messages, { format: 'anthropic', budget: digestBudget(ctx), keepFrom, countTokens: estimateFoldTokens, recallToolName: RECALL });
      if (!r.stats.compacted || r.digest.length === 0) return undefined;

      // /compact with instructions: the lines of the folded part that match them go in after the digest
      let summary = r.digest;
      const focus = (event.customInstructions ?? '').trim();
      if (focus.length > 0) {
        const asked = focus.length > 300 ? `${focus.slice(0, 300)}…` : focus;
        const brief = rebrief({ v: 1, format: 'anthropic', messages: messages.slice(0, keepFrom) }, focus, {
          maxTokens: 1200,
          countTokens: estimateFoldTokens,
          visible: r.digest,
          recallToolName: RECALL,
          against: `the instructions given with /compact ("${asked}")`,
        });
        if (brief.length > 0) summary += `\n\n${brief}`;
      }

      const mark: Mark = { v: 1, messages: keepFrom, ms: Math.round(performance.now() - t0), digestTokens: estimateFoldTokens(summary) };
      return {
        compaction: {
          summary,
          firstKeptEntryId: preparation.firstKeptEntryId,
          tokensBefore: preparation.tokensBefore,
          details: { foldback: mark },
        },
      };
    } catch (e) {
      say(ctx, `foldback could not fold this session (${e instanceof Error ? e.message : String(e)}). pi's own compaction runs.`, 'warning');
      return undefined;
    }
  });

  pi.on<{ compactionEntry: PiEntry; fromExtension: boolean }>('session_compact', (event, ctx) => {
    const mark = event.fromExtension ? markOf(event.compactionEntry) : undefined;
    if (mark === undefined) return;
    offerRecall();
    say(ctx, `foldback folded ${thousands(mark.messages)} messages into about ${thousands(mark.digestTokens)} tokens in ${mark.ms} ms. No model call.`);
  });

  // a session that is opened again, or a branch that is switched to, may already hold a digest
  pi.on<unknown>('session_start', (_event, ctx) => offerRecallIfFolded(ctx));
  pi.on<unknown>('session_tree', (_event, ctx) => offerRecallIfFolded(ctx));

  pi.registerCommand('foldback', {
    description: 'foldback: "off" hands compaction back to the model, "on" takes it again',
    handler: (args, ctx) => {
      const word = args.trim().toLowerCase();
      if (word === 'on' || word === 'off') on = word === 'on';
      const last = [...ctx.sessionManager.getBranch()].reverse().find((e) => e.type === 'compaction');
      const mark = markOf(last);
      const state = on ? 'foldback writes the summary when pi compacts: no model call.' : "foldback is off for this session: pi's model writes the summary.";
      const then =
        mark !== undefined
          ? ` The last compaction was foldback's: ${thousands(mark.messages)} messages, about ${thousands(mark.digestTokens)} tokens, ${mark.ms} ms.`
          : last !== undefined
            ? " The last compaction was the model's."
            : '';
      say(ctx, state + then);
    },
  });
}
