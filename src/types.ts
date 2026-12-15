/**
 * Shape of a message array.
 * - `anthropic`: Anthropic Messages.
 * - `openai`: OpenAI Chat Completions.
 * - `responses`: OpenAI Responses input items, including the OpenAI Agents SDK's items.
 * - `ai-sdk`: Vercel AI SDK model messages.
 */
export type Format = 'anthropic' | 'openai' | 'responses' | 'ai-sdk';

export type Role = 'system' | 'user' | 'assistant' | 'tool';

export type BlockKind = 'text' | 'thinking' | 'call' | 'result' | 'media' | 'other';

/** One piece of a message, normalised across wire formats. */
export interface Block {
  kind: BlockKind;
  /** Text payload: the text, the thinking, the call input as JSON, or the result text. */
  text: string;
  /** Tool name, on calls and on results once paired with their call. */
  name?: string;
  /** Parsed tool input, on calls and on results once paired. */
  input?: unknown;
  /** Call id that links a result to its call. */
  id?: string;
  /** True when a tool result reports a failure. */
  error?: boolean;
}

export interface Msg {
  role: Role;
  blocks: Block[];
  /** Position in the full history. */
  index: number;
}

/**
 * Everything the digest was built from. Keep it next to the conversation
 * (memory, disk, a database row): `recall` reads from it, and the next
 * `compact` call rebuilds the digest from it instead of from the old digest.
 */
export interface Archive {
  v: 1;
  format: Format;
  /** The full original history, in order, untouched. */
  messages: unknown[];
}

/** Relative share of the digest each section may use. A section that needs less passes its room on. */
export interface SectionWeights {
  /** The requests, one block each: what was asked, what was done, how it ended. */
  timeline: number;
  /** Files touched. */
  files: number;
  /** Shell commands run. */
  commands: number;
  /** Web addresses opened or named. */
  web: number;
  /** Tool calls that failed. */
  errors: number;
  /** The latest todo list or plan. */
  state: number;
  /** Code names (identifiers) the rest of the digest does not already show. */
  names: number;
  /** The latest request's work: the files it changed and what was run after the last change. */
  work: number;
}

export interface CompactOptions {
  /**
   * Target size, in tokens, of the compacted conversation: the digest plus the
   * recent messages kept word for word. System messages are not counted.
   * Default 8000.
   */
  budget?: number;
  /** Share of the budget spent on recent messages kept word for word. Default 0.25. */
  tailShare?: number;
  /** Token counter. Default: one token per four characters. */
  countTokens?: (text: string) => number;
  /** Wire format. Default: detected from the messages. */
  format?: 'auto' | Format;
  /** The archive a previous `compact` call on this conversation returned. */
  archive?: Archive;
  /** Tool names whose latest call holds session state (todo lists, plans). */
  stateTools?: RegExp;
  /**
   * Returns the part of a user message a person actually typed. Default:
   * strips blocks wrapped in harness tags such as <system-reminder>.
   */
  humanText?: (text: string) => string;
  /** Longest tool input or tool result, in characters, kept whole in the recent messages. Default 2000. */
  tailBlockChars?: number;
  /** Name of the recall tool the digest tells the model to use. `false` leaves the hint out. Default 'recall'. */
  recallToolName?: string | false;
  /**
   * How the digest tells its reader to open a ref when there is no recall tool
   * to call: a shell command, say. It takes the place of "call the `recall`
   * tool" in the digest's opening line. Default: the tool named by `recallToolName`.
   */
  recallHint?: string;
  /** Overrides for the section shares. */
  weights?: Partial<SectionWeights>;
  /**
   * How much each measurement of a line counts towards keeping it. Default:
   * the constants shipped with the package. For experiments; see src/weights.ts.
   */
  lineWeights?: Record<'ask' | 'reply' | 'note' | 'call', readonly number[]>;
  /** Compact even when the conversation already fits the budget. Default false. */
  force?: boolean;
  /**
   * Index of the first message the caller keeps itself. Set it when something
   * else decides where the cut falls: a coding agent's own compaction, say,
   * which hands over a summary and keeps its recent messages. The digest then
   * covers exactly the messages before this one, `budget` is the size of the
   * digest alone, and the messages from here on are returned as they are.
   */
  keepFrom?: number;
}

export interface CompactStats {
  /** False when the conversation already fitted and was returned as it was. */
  compacted: boolean;
  /** Messages in the full history. */
  messages: number;
  /** Messages kept word for word after the digest. */
  tailMessages: number;
  /** Turns (one user request and the work that followed) folded into the digest. */
  turns: number;
  /** Characters of text in the full history. */
  inputChars: number;
  /** Estimated tokens in the full history (characters / 4). */
  inputTokens: number;
  /** Tokens in the digest plus the kept messages, by `countTokens`. */
  outputTokens: number;
  /** Tokens in the digest alone. */
  digestTokens: number;
}

export interface CompactResult {
  /** Ready to send: system messages, then the digest as one user message, then the recent messages. */
  messages: unknown[];
  /** The digest text. Empty when nothing was compacted. */
  digest: string;
  /** Keep this. `recall` and the next `compact` call need it. */
  archive: Archive;
  stats: CompactStats;
}

export interface RecallRequest {
  /** A ref printed in the digest: `t12` (a turn), `m340` (a message) or `m340.2` (one block). */
  ref?: string;
  /** Free text to search the archive for. */
  query?: string;
  /** Longest reply, in characters. Default 6000. */
  maxChars?: number;
  /** Skip this many characters of a long block. Default 0. */
  offset?: number;
}
