# foldback

Compact an AI chat history in milliseconds, by rule.

When an agent's conversation outgrows its context window, the usual fix is to ask a model to summarise it. On a long session that takes two to three minutes and a full-context model call. foldback does the same job with no model at all: it reads the message array, writes a structured digest of everything old, keeps the most recent messages word for word, and returns. The same input always gives the same output, and everything it cut can be read back on demand.

- **Instant.** 64 ms median on real agent sessions with a median of 1.6 million tokens of history. The LLM compaction recorded for the same sessions took 162 s median.
- **Deterministic.** Pure rules. No model, no embeddings, no network, no randomness.
- **Recoverable.** The digest carries refs like `[t12]` and `[m340.2]`. A `recall` tool reads the original turn, message or tool result back, or searches everything that was cut.
- **No drift.** Compacting again rebuilds the digest from the original messages, never from an older digest.
- **Zero dependencies.** TypeScript, ESM, Node 18+. Works on Anthropic Messages and OpenAI Chat Completions message arrays.

## How it compares with LLM compaction

Measured on recorded Claude Code sessions, each compacted to the same size the LLM's result had. Method and limits are in [Benchmark](#benchmark).

| | LLM compaction | foldback | keep only the last N tokens |
|---|---|---|---|
| Time, median | 162 s | 64 ms | - |
| Things the session went on to use that were still in context | 23.3% | 47.0% | 14.4% |
| File paths | 27.1% | 46.9% | 15.0% |
| File names | 37.7% | 52.4% | 14.8% |
| Code names | 18.7% | 45.4% | 13.8% |
| Web addresses | 11.1% | 51.3% | 17.9% |

499 compactions in 22 conversations, none of which were used to tune the defaults. foldback kept more than the LLM in 451 of the 472 compactions with enough items to score, and less in 15.

What these numbers do not show: an LLM summary is written prose. It states intent and decisions in a way a rule cannot, and foldback's output shares only 36.8% of the specific words in the LLM's own summaries. Whether a model continues a task equally well from a digest is not measured here, because that needs model calls.

## Install

```bash
npm install foldback
```

## Use

```ts
import { compact } from 'foldback';

const { messages, archive, stats } = compact(history, { budget: 8000 });

// Send `messages` to the model in place of `history`.
// Keep `archive`: it is the full original history.
```

`history` is the array you already send to the API. `budget` is the size you want back, in tokens, not counting system messages. If the conversation already fits, it comes back untouched.

### Let the model read back what was cut

```ts
import { recall, recallTool } from 'foldback';

const tools = [...yourTools, recallTool('anthropic')]; // or recallTool('openai')

// When the model calls the tool:
const text = recall(archive, toolUse.input); // { ref: 't12' } | { ref: 'm340.2' } | { query: 'rate limit' }
```

### Compact again later

```ts
const next = compact([...messages, ...newMessages], { budget: 8000, archive });
```

With the archive, the digest is rebuilt from the original messages every time, so detail does not erode over repeated compactions. Compacting the full history in one go and compacting it in stages give the same result.

### Claude Code transcripts

```ts
import { readFileSync } from 'node:fs';
import { parseClaudeCode } from 'foldback/claude-code';

const history = parseClaudeCode(readFileSync(transcriptPath, 'utf8'));
```

## What the digest looks like

Fourteen requests, 117 messages, 16,079 tokens in, 1,314 out (shortened here):

```text
<foldback v="1" covered="117" tail="3">
Digest of the conversation so far, built by rule from the original messages (no model wrote it). Refs in
brackets point at the originals: [t12] is a whole turn, [m340] a message, [m340.2] one block. To read one in
full, or to search everything that was cut, call the `recall` tool. The most recent messages follow this
digest word for word.

## Timeline
[t1] USER: Request 1: please make handler_1 in mod_1.ts validate its input and keep the tests green.
did: 3 calls · Bash Edit Read · changed mod_1.ts
...
[t13] USER: Request 13: please make handler_13 in mod_13.ts validate its input and keep the tests green.
did: 3 calls · Bash Edit Read · changed mod_13.ts
~ Reading mod_13.ts first to see how handler_13 is built.
> Read mod_13.ts [m103.0]
> $ npm test -- mod_13 [m105.0]
~ Tests pass, adding the validation now.
> Edit mod_13.ts [m107.0]
ASSISTANT: Done with module 13: handler_13 now rejects empty input with ValidationError_13, and the tests for mod_13.ts pass.

## Files
w written, e edited, r read, s searched, x used in a command; @ last turn; (names defined)
root: /work/app/src/
mod_13.ts e r @t13 (checkShape_13)
mod_14.ts r @t14
...

## Commands
run from: /work/app ×14
npm test ×14 (4 failed) @t14: npm test -- mod_14

## Web
https://docs.example.com/guide/validation-10?ref=agent @t10

## Errors
@t12 Bash npm test: Error: expected handler_12 to reject empty input (case 12) ×4 [m97.0] (later succeeded)

## Names
ValidationError_7, ValidationError_6, ValidationError_5, ...
</foldback>
```

## How it works

The output is the system messages, then one user message holding the digest, then the most recent messages unchanged.

1. **Turns.** The history is split into turns: one typed request and everything the assistant did until the next. Text a harness injected into user messages (anything wrapped in tags such as `<system-reminder>`) is not counted as a request.
2. **Timeline.** Each turn becomes an entry: the request, a one-line count of the tool calls, and the assistant's closing reply. Requests and replies are kept whole where there is room and clipped from the middle where there is not. When there are too many turns for every request to stay readable, the oldest go and the digest says which. The latest turns also list their tool calls and working notes one per line, because that is where the work in progress lives.
3. **Ledgers.** One pass over the tool calls collects the files touched (ranked by how recently and how often, and by whether anyone named them in their own words), the commands run and the folders they ran from, the web addresses opened, the failures that never came right, the latest todo list or plan, and the code names used.
4. **Budget.** Each section gets a share of the budget. A section that needs less passes its room on. The result is checked against your token counter and shrunk if it is over.
5. **Recent messages.** The last quarter of the budget is spent on the newest messages, word for word. A cut is only made where the kept part starts cleanly: a tool result never loses its call. Oversized tool inputs and results in the kept part are clipped with a ref to the original. A request still waiting for its reply, and a tool call still waiting for its result, are always kept.
6. **Recall.** Every ref in the digest resolves against the archive, and a search covers everything that was cut.

## Options

```ts
compact(messages, {
  budget: 8000,            // tokens for the digest plus the kept messages
  tailShare: 0.25,         // share of the budget for recent messages kept word for word
  countTokens: (text) => n, // your tokenizer; default is characters / 4
  format: 'auto',          // 'anthropic' | 'openai'
  archive,                 // from the previous compact() call on this conversation
  stateTools: /todo|plan|checklist/i, // tools whose latest call holds the plan
  humanText: (text) => text,           // returns the part of a user message a person typed
  tailBlockChars: 2000,    // longest tool input or result kept whole in the recent messages
  recallToolName: 'recall', // or false to leave the hint out of the digest
  weights: { files: 0.3 }, // section shares: requests, work, files, commands, web, errors, state, terms
  force: false,            // compact even when the conversation already fits
});
```

`compact` returns `{ messages, digest, archive, stats }`. `stats` has the message and turn counts and the token counts before and after.

## Benchmark

Claude Code writes every session to a transcript and, when it compacts one, records how long the model took, the summary it wrote and the messages it kept. The transcript also holds everything that happened next. So every recorded compaction is a test case that needs no model call:

1. Take the conversation as it stood at the compaction (the full original history).
2. Compact it with foldback to the size the LLM's result had.
3. Collect what the session went on to use: file paths, file names, code names and web addresses the assistant wrote after the compaction that came from before it, and that nothing after it had shown again.
4. Count how many of those each compacted context still contained. The third column is a plain baseline: the last N tokens of the history.

A second measure takes the words and numbers in the LLM's summary that are particular to that conversation and counts how many foldback's output also contains.

### Public transcripts

Six compactions from the MIT-licensed [crispwisp/wisp-claude-code-sessions](https://huggingface.co/datasets/crispwisp/wisp-claude-code-sessions) dataset. Anyone can rerun this:

```bash
npm run bench:public
```

| | LLM compaction | foldback | last N tokens |
|---|---|---|---|
| Time, median | 136 s | 13 ms | - |
| Still in context, all kinds (126 items) | 36.5% | 54.0% | 24.6% |
| File paths | 34.7% | 28.6% | 26.5% |
| File names | 68.0% | 64.0% | 32.0% |
| Code names | 24.0% | 76.0% | 20.0% |
| Specifics of the LLM's summary also present | 100% | 41.5% | 28.1% |

Six compactions is a small sample: the LLM is ahead on file paths and file names here, foldback on code names and overall.

### Private transcripts

A larger set of one developer's own sessions: 561 compactions in 26 conversations, median 1.7 million tokens of history each. The transcripts are private, so only aggregate numbers are given. The defaults were tuned on 4 of the conversations (62 compactions); the other 22 (499 compactions) were held out and are the numbers in the table at the top.

| | Tuning set | Held out |
|---|---|---|
| Compactions | 62 | 499 |
| LLM time, median | 112 s | 162 s |
| foldback time, median / slowest | 71 ms / 170 ms | 64 ms / 537 ms |
| Still in context: LLM / foldback / last N tokens | 21.6% / 46.2% / 11.6% | 23.3% / 47.0% / 14.4% |
| File paths: LLM / foldback | 24.6% / 42.0% | 27.1% / 46.9% |
| File names: LLM / foldback | 50.0% / 49.1% | 37.7% / 52.4% |
| Code names: LLM / foldback | 12.9% / 47.5% | 18.7% / 45.4% |
| Web addresses: LLM / foldback | 12.8% / 45.9% | 11.1% / 51.3% |
| Specifics of the LLM's summary also in foldback's output | 38.0% | 36.8% |

Run it on your own transcripts (it reads `~/.claude/projects`, prints aggregates only, and sends nothing anywhere):

```bash
npm run bench
```

### Limits

- The measures are proxies. They count names and words, not understanding. No model was run on the compacted contexts, so "continues the task as well" is not shown.
- An LLM summary reads better than a digest. It can say why something was decided; a rule can only keep what was said.
- The LLM compaction in these transcripts saw its own earlier summary plus the newer messages. foldback was given the full original history, which is how it is meant to be used (keep the archive).
- The private set is 26 conversations from one person's work. The defaults were tuned on 4 of them. Before any tuning, an untuned first version was run once on the whole set; after that, only the tuning conversations were looked at until the final run.
- The LLM time is the duration Claude Code recorded for compactions it ran when the context filled up. Compactions it had prepared in advance were recorded as near-instant and are left out of the time figures.

## Prior work

Dropping old tool outputs instead of summarising them was shown to hold up against LLM summaries on coding agents by Lindenbauer et al., ["The Complexity Trap"](https://arxiv.org/abs/2508.21433) (2025).

## Development

```bash
npm install
npm test
```

## License

MIT
