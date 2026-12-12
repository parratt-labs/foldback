# foldback

Compact an AI chat history in milliseconds, by rule.

When an agent's conversation outgrows its context window, the usual fix is to ask a model to summarise it. On a long session that takes two to three minutes and a full-context model call. foldback compacts with no model at all: it reads the message array, writes a digest of everything old in the conversation's own words, keeps the most recent messages word for word, and returns. The same input always gives the same output, and everything it cut can be read back on demand. Because it costs milliseconds, it can also do what a summary cannot: when the next message arrives, it quotes the old lines that message is about.

- **Instant.** 105 ms median on real agent sessions with a median of 2.0 million tokens of history. The LLM compaction recorded for the same sessions took 153 s median.
- **Deterministic.** Pure rules. No model, no embeddings, no network, no randomness.
- **Recoverable.** The digest carries refs like `[t12]` and `[m340.2]`. A `recall` tool reads the original turn, message or tool result back, or searches everything that was cut.
- **Briefs each message.** `rebrief` finds the archived lines that match a new message and quotes them in front of it, in about 2 ms. A summary is written before anyone knows what will be asked next; this is written after.
- **No drift.** Compacting again rebuilds the digest from the original messages, never from an older digest.
- **Zero dependencies.** TypeScript, ESM, Node 18+. Works on Anthropic Messages and OpenAI Chat Completions message arrays.

## How it compares with LLM compaction

Two tests, and a check of the rebuilt version that needs no model. They do not say the same thing, so all three are here. Method and limits are in [Benchmark](#benchmark).

### What is still in context

Recorded Claude Code sessions, each compacted to the size the LLM's result had. The measure is how much of what the session went on to use (file paths, file names, code names, web addresses) was still in the compacted context.

| | LLM compaction | foldback | keep only the last N tokens |
|---|---|---|---|
| Time, median | 153 s | 105 ms | - |
| Things the session went on to use that were still in context | 26.0% | 30.9% | 17.5% |
| File paths | 26.5% | 33.7% | 17.7% |
| File names | 40.7% | 39.5% | 20.6% |
| Code names | 22.0% | 26.8% | 16.6% |
| Web addresses | 11.9% | 37.0% | 13.2% |

150 compactions in 18 conversations, none of which were used to tune the defaults. foldback kept more than the LLM in 101 of the 138 compactions with enough items to score, and less in 25. The first version of the digest was mostly lists of names and scored 44.8% here; it then lost the question test below. The rebuilt digest spends that room on lines of the conversation instead.

### What a model can answer from it

DeepSeek and Grok were asked questions about public sessions and had to answer from each compacted version. On the 5 compactions Claude Code recorded there (81 questions):

| Questions answered correctly from | DeepSeek (`deepseek-flash`) | Grok (`grok-4.3`) |
|---|---|---|
| Claude Code's own compaction | 64% (52/81) | 68% (55/81) |
| foldback, same size | 35% (28/81) | 25% (20/81) |
| foldback with the recall tool | 94% (76/81) | 43% (35/81) |
| The last N tokens, same size | 19% (15/81) | 19% (15/81) |
| Nothing (floor) | 0% (0/81) | 0% (0/81) |

That run was of the first version of the digest, which listed requests, files and names. As something to read once it lost to the LLM's summary by a wide margin: it held the names and paths and few of the facts between them. Where the model could call `recall` the picture turned for a model that uses it (DeepSeek, 94%) and not for one that stops looking early (Grok).

The digest has since been rebuilt out of the conversation's own lines, and `rebrief` was added. A check that needs no model (is the reference answer present in what the reader is given?) puts the rebuilt digest alone still short of the LLM's summary, and the digest with a brief for the question well ahead of it at the same total size:

| Reference answers present in the context | Windows, at DeepSeek's summary size | Windows, at Grok's summary size | Claude Code's recorded compactions |
|---|---|---|---|
| LLM summary | 70% | 55% | 68% |
| foldback digest, first version | 65% | 42% | 53% |
| foldback digest, rebuilt | 68% | 43% | 54% |
| foldback digest plus a brief for the question, same total size | 92% | 79% | 83% |

Present is not the same as answered: in the run above, DeepSeek got 84% of the answers that were present in an LLM summary right, and Grok 74%. And these are the cases the rebuild was developed on. The rebuilt version has not been put in front of a model yet; `npm run bench:fresh` does that on public sessions nothing was tuned on.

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

### Brief the model on each new message

```ts
import { rebrief } from 'foldback';

// when the next message arrives
const brief = rebrief(archive, userText, { maxTokens: 600, visible: messages });
messages.push({ role: 'user', content: brief ? `${brief}\n\n${userText}` : userText });
```

`rebrief` looks through the whole archive (requests, replies, tool inputs and tool results) for the lines that share the message's words, counting words that are rare in the conversation for more, and returns them word for word with the ref of each original. It returns `''` when nothing matches. `visible` is what the model can already see, so those lines are not repeated. Nothing earlier in the prompt changes, so a provider's prompt cache stays valid. The first call on an archive builds an index (about 60 ms on 350 thousand tokens of history); later calls take about 2 ms. A brief left in an earlier message is ignored when the conversation is compacted again.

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

Fourteen requests, 117 messages, 16,079 tokens in, 1,467 out (shortened here):

```text
<foldback v="1" covered="117" tail="3">
Digest of the conversation so far, built by rule from the original messages (no model wrote it). Refs in
brackets point at the originals: [t12] is a whole turn, [m340] a message, [m340.2] one block. To read one in
full, or to search everything that was cut, call the `recall` tool. The most recent messages follow this
digest word for word.

## Timeline
One block per request, oldest first, in the original words. Under a request: `|` more of what the person
wrote, `>` a tool call (→ the telling line of what came back, ✗ it failed), `~` a working note of the
assistant, `=` its closing reply. Lines were picked by rule; what is missing is in the originals.
[t1] USER: Request 1: please make handler_1 in mod_1.ts validate its input and keep the tests green.
  > Read mod_1.ts [m3.0]
  = Done with module 1: handler_1 now rejects empty input with ValidationError_1, and the tests for mod_1.ts pass.
...
[t9] USER: Request 9: please make handler_9 in mod_9.ts validate its input and keep the tests green.
  ~ Reading mod_9.ts first to see how handler_9 is built.
  > Read mod_9.ts [m69.0]
  ~ The test for handler_9 fails on empty input, fixing the guard.
  = Done with module 9: handler_9 now rejects empty input with ValidationError_9, and the tests for mod_9.ts pass.
...
[t13] USER: Request 13: please make handler_13 in mod_13.ts validate its input and keep the tests green.
  ~ Reading mod_13.ts first to see how handler_13 is built.
  > Read mod_13.ts [m103.0]
  > $ npm test -- mod_13 [m105.0]
  > edit mod_13.ts: if (!input) throw new ValidationError_13('empty'); ⏎ function checkShape_13() {}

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
ValidationError_4, ValidationError_3, ValidationError_2
</foldback>
```

And the brief for a next message of "Why did the test for handler_6 fail?", at 150 tokens:

```text
<foldback-brief>
Lines from earlier in this conversation that match the message below, found by rule and quoted word for word
([m12.3] is the original; `recall` reads it in full).
[m48.0] ASSISTANT:
  The test for handler_6 fails on empty input, fixing the guard.
[m48.1] call Edit:
  handler_6(input) {
  if (!input) throw new ValidationError_6('empty');
...
</foldback-brief>
```

## How it works

The output is the system messages, then one user message holding the digest, then the most recent messages unchanged.

1. **Turns.** The history is split into turns: one typed request and everything the assistant did until the next. Text a harness injected into user messages (anything wrapped in tags such as `<system-reminder>`) is not counted as a request.
2. **Lines.** Each turn is broken into lines: what the person wrote, the assistant's working notes, one line per tool call, and the lines of its closing reply. A tool call line holds the command or the change and the telling line of what came back: the error line of a failure, otherwise the output line the assistant went on to talk about.
3. **Scores.** Every line is measured about fifty ways: who wrote it, where it sits in its message, whether it holds a number, a path, a hash or an error word, how far back it is, whether its words come up again later. A weighted sum of the measurements gives the line's worth. The weights were fitted once, by logistic regression, on recorded compactions, where the label is whether the summary a model wrote reflects the line (`bench/fit.ts`). They ship as plain constants in `src/weights.ts`. No text is learned, and nothing is fitted at run time.
4. **Fill.** The room is filled with the lines worth most per character. A line counts for less when the lines already chosen say the same words, so the digest does not repeat itself. A line is shown under its request, so the first line taken from a request also pays for the request's opening line. The lists after the timeline (files ranked by how recently and how often they were touched, commands and the folders they ran from, web addresses, failures that never came right, the latest todo list or plan, code names) take a small share each, and a list that needs less passes its room on. The result is checked against your token counter and shrunk if it is over.
5. **Recent messages.** A quarter of the budget is spent on the newest messages, word for word. A cut is only made where the kept part starts cleanly: a tool result never loses its call. Oversized tool inputs and results in the kept part are clipped with a ref to the original. A request still waiting for its reply, and a tool call still waiting for its result, are always kept.
6. **Recall.** Every ref in the digest resolves against the archive, and a search covers everything that was cut.
7. **Brief.** For a new message, `rebrief` scores every archived line by the words it shares with the message, rare words counting for more and word endings ignored, and quotes the best ones up to the size you allow.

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
  weights: { files: 0.3 }, // section shares: timeline, files, commands, web, errors, state, names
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

Five compactions from the MIT-licensed [crispwisp/wisp-claude-code-sessions](https://huggingface.co/datasets/crispwisp/wisp-claude-code-sessions) dataset. Anyone can rerun this:

```bash
npm run bench:public
```

| | LLM compaction | foldback | last N tokens |
|---|---|---|---|
| Time, median | 136 s | 58 ms | - |
| Still in context, all kinds (122 items) | 36.9% | 36.1% | 24.6% |
| File paths | 36.2% | 27.7% | 25.5% |
| File names | 68.0% | 52.0% | 32.0% |
| Code names | 22.9% | 37.5% | 20.8% |
| Specifics of the LLM's summary also present | 100% | 46.0% | 27.7% |

Five compactions is a small sample. The model-in-the-loop numbers further down were measured on the first version of the digest.

### Private transcripts

A larger set of one developer's own sessions: 188 compactions in 22 conversations, median 2.1 million tokens of history each. The transcripts are private, so only aggregate numbers are given. The defaults were tuned on 4 of the conversations (38 compactions); the other 18 (150 compactions) were held out and are the numbers in the first table at the top.

| | Tuning set | Held out |
|---|---|---|
| Compactions | 38 | 150 |
| LLM time, median | 107 s | 153 s |
| foldback time, median / slowest | 80 ms / 174 ms | 105 ms / 313 ms |
| Still in context: LLM / foldback / last N tokens | 24.8% / 31.1% / 14.7% | 26.0% / 30.9% / 17.5% |
| File paths: LLM / foldback | 26.4% / 36.0% | 26.5% / 33.7% |
| File names: LLM / foldback | 50.6% / 41.0% | 40.7% / 39.5% |
| Code names: LLM / foldback | 16.8% / 25.1% | 22.0% / 26.8% |
| Web addresses: LLM / foldback | 14.3% / 31.1% | 11.9% / 37.0% |
| Specifics of the LLM's summary also in foldback's output | 41.6% | 40.1% |

A session resumed from an earlier point starts a new transcript file with a copy of the same compaction. Each compaction is counted once.

Run it on your own transcripts (it reads `~/.claude/projects`, prints aggregates only, and sends nothing anywhere):

```bash
npm run bench
```

### With a model in the loop

`bench/live.ts` asks models questions instead of counting names. For each case a model (`grok-4.3`) writes questions from the original text, each with a short answer and a quote that must be found in the original; questions whose quote is not there are dropped. DeepSeek and Grok then answer from each compacted version, and a judge (`grok-4.20-0309-non-reasoning`) that does not know which version an answer came from marks it against the reference. An answer of "unknown" is wrong. Only the public transcripts were used.

**Recorded compactions.** The 5 compactions Claude Code recorded: its own summary and the messages it kept, against foldback at the same size (about 4,247 tokens, from a median of 174 thousand tokens of history). The table is in [What a model can answer from it](#what-a-model-can-answer-from-it). With `recall`, DeepSeek made 37 lookups a case and read back 20,882 tokens; Grok made 11 and read back 9,791.

**Windows.** 8 stretches of about 50,000 tokens. The model under test wrote the summary itself, which took 27 s (DeepSeek) and 27 s (Grok) at the median; foldback compacted the same stretch to the size of that summary in 4 ms. 133 questions:

| Questions answered correctly from | DeepSeek (`deepseek-flash`) | Grok (`grok-4.3`) |
|---|---|---|
| The full text (ceiling) | 95% (127/133) | 87% (116/133) |
| The model's own summary | 65% (87/133) | 43% (57/133) |
| foldback, same size | 59% (78/133) | 26% (35/133) |
| foldback with the recall tool | 96% (128/133) | 53% (70/133) |
| The last N tokens, same size | 23% (31/133) | 9% (12/133) |
| Nothing (floor) | 0% (0/133) | 0% (0/133) |
| Size of the compacted versions, tokens | 4,340 | 1,604 |

- DeepSeek: foldback against its own summary is within noise (only foldback right on 21 questions, only the summary on 30; sign test p = 0.26). Every other gap in these tables is not.
- Grok wrote summaries about a third the size of DeepSeek's, and foldback was held to that size. At 1,547 tokens the digest has little room.
- `recall` is not free. DeepSeek made 25 lookups a case and read back 16,009 tokens, about four times the size of the compacted context. Grok made 10.

```bash
DEEPSEEK_API_KEY=... XAI_API_KEY=... npm run bench:live
```

This sends the public transcripts to those two providers. A full run cost about $3.30 of xAI credit and $0.40 of DeepSeek credit in December 2026. Replies are cached on disk, so a rerun is free.

**Since that run.** The digest was rebuilt and `rebrief` added, and the 13 cases above became the development set. The bench gained three things:

- `bench/presence.ts` (`npm run bench:presence`) reuses the questions of the run above (it reads the result file `npm run bench:live` leaves in `bench/results`) and checks, with no model, whether each reference answer is present in what a reader would be given: word for word, or at least 80% of its words within 300 characters of each other. It is the source of the second table at the top. It also reports how many answers are among the lines foldback could show at all (94% on the windows) and which kind of line holds the ones it left out.
- `bench/fit.ts` fits the line weights. For every line foldback could show, the label is whether the summary a model wrote of the same conversation reflects it; a logistic regression per kind of line learns which measurements predict that. It was run on the 38 compactions of the private tuning conversations (37,883 lines). Only the fitted numbers leave it.
- `bench/live.ts` has three more arms. `brief` gives the reader the digest at 60% of the LLM summary's size plus a brief written for each question at 40%, one request per question. `llm1` asks the LLM summary one question per request, which is the like-for-like control for `brief`. `next` asks each version for its next step and has the judge compare it with what the session really did next.

`npm run bench:fresh` runs those arms on a verdict set nothing was tuned on: five sessions by three other authors (listed in `bench/fetch-public.ts`), cut into 8 windows and 2 recorded compactions. It needs the same two keys and sends those public sessions to the same two providers. It has not been run yet, so there is no model-in-the-loop result for the rebuilt version.

### Limits

- The first test counts names and words, not understanding. The second asks questions, which is closer, but answering questions is still not finishing a task: no agent was run to the end of a job from a compacted context.
- An LLM summary reads better than a digest. It can say why something was decided; a rule can only keep what was said. The second test shows how much that matters.
- The questions in the second test were written by a model, which will tend to ask about what a model finds worth keeping. That favours the LLM summary. It covers 13 cases from 3 public conversations, with one judge model.
- The rebuilt digest and the brief have so far only been measured by the presence check, and on the cases they were developed on. That check counts an answer as there when its words are there; whether a model then answers right, and on sessions it has not seen, is what the fresh run is for.
- A brief is written for a message, so it helps when the next message says what it is about. A message like "carry on" gets no brief, and the digest has to do.
- The line weights were fitted on 4 conversations of one person's work.
- The LLM compaction in the recorded transcripts saw its own earlier summary plus the newer messages. foldback was given the full original history, which is how it is meant to be used (keep the archive).
- The private set is 22 conversations from one person's work. The defaults were tuned on 4 of them: the list settings against the first test, the line weights against whether the recorded summary reflects each line. Before any tuning, an untuned first version was run once on the whole set; after that, only the tuning conversations were looked at until the final run.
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
