![A long AI chat that has run out of room goes through foldback, with no AI call. The lines that matter are picked out and it comes out as a short chat that fits again, with the latest messages kept. It compacts in 0.1 seconds, where an AI summary takes 153 seconds, and gives up to 30% more right answers.](https://raw.githubusercontent.com/kyleparratt-98/foldback/main/docs/hero.png)

# foldback

**Instant chat compaction that remembers up to 30% more than an AI-written summary.**

Long AI chats run out of room. The usual fix is the one Claude Code uses: it sends the whole conversation to the model and waits for a summary. On a long coding session that takes about two and a half minutes, and the summary still drops things you needed.

foldback does the same job with plain code. There's no model call, so it takes about a tenth of a second. Give it the same chat twice and you get the same result twice. The full history stays on the side, and anything it cuts can be read back later.

## Results

Time to compact a long Claude Code session, median of 150 real compactions:

```text
Claude Code's compaction   153 s   ██████████████████████████████
foldback                   0.1 s   ▏
```

Speed only matters if the important stuff survives, so we tested that too. We took coding sessions that other people have published, ones foldback was never tuned on, and squashed the older part of each. Then DeepSeek and Grok answered 169 questions that only the squashed part could answer, like "which file did we change?" or "what was the error?". Questions answered right:

```text
DeepSeek   foldback             ████████████████████  67%
           AI-written summary   ████████████████      52%

Grok       foldback             █████████████████     56%
           AI-written summary   █████████████         44%
```

That's 30% more right answers with DeepSeek and 25% more with Grok. foldback's version was never bigger than the summary it was up against.

## Use it

```bash
npm install foldback
```

### In an agent framework

foldback plugs into the Vercel AI SDK, LangChain and the OpenAI Agents SDK. Before each model call it folds the chat, puts the brief in front of the newest message, and gives the model a `recall` tool. Your own copy of the chat is never changed.

```ts
// Vercel AI SDK
import { foldback } from 'foldback/ai-sdk';

const fb = foldback({ window: 200_000 }); // the model's context window, in tokens
const result = streamText({
  model,
  messages,
  tools: { ...tools, recall: fb.recall },
  prepareStep: fb.prepareStep,
});
```

```ts
// LangChain
import { createAgent } from 'langchain';
import { foldback } from 'foldback/langchain';

const agent = createAgent({ model, tools, middleware: [foldback({ window: 400_000 })] });
```

```ts
// OpenAI Agents SDK
import { Agent } from '@openai/agents';
import { foldback } from 'foldback/openai-agents';

const fb = foldback({ window: 400_000 });
const agent = new Agent({ name: 'coder', instructions, tools: [...tools, fb.recall] });
const result = await fb.run(agent, input, { session }); // the SDK's run(), with folding
```

Nothing changes until the chat fills 70% of the window. Then the older part is folded and the request shrinks to well under half the window. New messages build on that until it fills up again. In between, every request starts exactly like the one before it, so the provider's prompt cache keeps working. foldback counts three characters a token, which is on the safe side for code and English. Pass `countTokens` with your model's tokenizer to be exact, or for other languages.

Tested with AI SDK 5, 6 and 7, LangChain 1, and the OpenAI Agents SDK from 0.10. We also ran all three live, with DeepSeek and Grok and a 1M-token window, on public coding sessions joined into one chat of about 1.8 million tokens. Every request came to about a quarter of the window, and later steps were read from the prompt cache. Through all three adapters, DeepSeek opened the folded-away messages with `recall` and quoted the start of the chat exactly.

### In your own loop

```ts
import { fold } from 'foldback';

// before every model call, with the whole history
const { messages, archive } = fold(history, { window: 200_000 });
// send `messages`, and keep adding to `history`
```

`history` is the message array you already send: Anthropic, OpenAI Chat Completions, OpenAI Responses or AI SDK messages. The same history always folds the same way, so there's nothing to store between requests.

Don't skip the brief. On its own, foldback's compacted chat scored below the AI summary in the test above. The brief is what puts it ahead: when a new message arrives, it finds the old lines that message is about and quotes them word for word, right before it. A summary can't do that, because it was written before anyone knew what would come next. `fold()` and the adapters add it for you. It takes about 2 ms and is left out when nothing matches.

### Let the model look things up

Nothing foldback cuts is lost. Give the model the `recall` tool and it can open any earlier message or search the whole history. The adapters add it for you.

```ts
import { recall, recallTool } from 'foldback';

const tools = [...yourTools, recallTool('anthropic')]; // or 'openai', 'responses', 'ai-sdk'

// when the model calls it
const text = recall(archive, toolUse.input); // { ref: 't12' } or { query: 'rate limit' }
```

### Fold by hand

`fold()` is `compact()` and `rebrief()` put together. Use those two to decide for yourself when to compact. `budget` is the size you want back, in tokens, and a chat that already fits comes back unchanged.

```ts
import { compact, rebrief } from 'foldback';

const { messages, archive } = compact(history, { budget: 80_000 });
const brief = rebrief(archive, userText, { maxTokens: 600, visible: messages });
messages.push({ role: 'user', content: brief ? `${brief}\n\n${userText}` : userText });

// to compact again, pass the archive back: it rebuilds from the original messages,
// so detail doesn't wear away after several compactions
const next = compact([...messages, ...newMessages], { budget: 80_000, archive });
```

If you only store the compacted chat, store the archive with it. `saveArchive(archive)` turns it into a string, images included, and `loadArchive(text)` brings it back.

### Claude Code transcripts

```ts
import { readFileSync } from 'node:fs';
import { parseClaudeCode } from 'foldback/claude-code';

const history = parseClaudeCode(readFileSync(transcriptPath, 'utf8'));
```

## What the model sees

The older part of the chat turns into one message like this (shortened):

```text
<foldback v="1" covered="117" tail="3">
## Timeline
[t9] USER: Request 9: please make handler_9 in mod_9.ts validate its input and keep the tests green.
  ~ Reading mod_9.ts first to see how handler_9 is built.
  > Read mod_9.ts [m69.0]
  ~ The test for handler_9 fails on empty input, fixing the guard.
  = Done with module 9: handler_9 now rejects empty input with ValidationError_9, and the tests for mod_9.ts pass.

## Errors
@t12 Bash npm test: Error: expected handler_12 to reject empty input (case 12) ×4 [m97.0] (later succeeded)
</foldback>
```

Each request keeps its own words, with the tool calls and replies that mattered underneath. A tag like `[m69.0]` points at the original message, which `recall` can open.

## How it works

foldback splits the chat into requests and the work that followed each one. It breaks that work into lines: what was asked, the assistant's notes, each tool call with the bit of output that mattered, and the final reply. Every line gets a score from about fifty simple measurements, such as whether it holds a file path or an error, or how often its words come up again later. The weights behind the score were fitted once on real compactions and ship as plain numbers in `src/weights.ts`. Nothing is learned while it runs.

The best lines fill the space you give it. A quarter of that space goes to the newest messages, kept word for word, and a tool result never gets split from the call that made it.

## Options

```ts
fold(history, {
  window: 128_000,           // the model's context window, in tokens
  trigger: 89_600,           // fold once the chat passes this (default 70% of window)
  budget: 51_200,            // what a fold brings it down to (default 40% of window)
  briefTokens: 600,          // longest brief; 0 leaves it out
  briefPlacement: 'inside',  // or 'before': the brief as a message of its own
  countTokens: (text) => n,  // your tokenizer (default: characters / 3, safe for code)
  // and the compact() options below, apart from archive and force
});

compact(history, {
  budget: 80_000,            // tokens to send: the compacted part plus the kept messages
  tailShare: 0.25,           // share of the budget for the newest messages
  countTokens: (text) => n,  // your tokenizer (default: characters / 4)
  format: 'auto',            // or 'anthropic' | 'openai' | 'responses' | 'ai-sdk'
  archive,                   // from the last compact() call on this chat
  stateTools: /todo|plan|checklist/i, // tools whose latest call holds the plan
  humanText: (text) => text, // the part of a user message a person typed
  tailBlockChars: 2000,      // longest tool input or result kept whole
  recallToolName: 'recall',  // or false to leave the recall hint out
  weights: { files: 0.3 },   // room per section: timeline, files, commands, web, errors, state, names
  force: false,              // compact even if the chat already fits
});
```

`fold` returns `{ messages, archive, compacted, tokens, sources }` and `compact` returns `{ messages, digest, archive, stats }`. The adapters take the same options as `fold`, except `format` and `briefPlacement`, which they set themselves. The core has zero dependencies and runs on Node 18 or newer. Each adapter uses the framework you already have installed.

## Limits

A summary can explain why something was decided. foldback can only keep what was actually said. `recall` only helps if the model calls it: in the live run Grok 4.3 mostly answered from the digest instead, so it missed a detail only `recall` could give. The brief works from the words of the new message, so a message like "carry on" gets no brief. Exact error messages are where it's weakest. And the test asked questions about the chat: nobody has yet run an agent to the end of a job from a foldback-compacted chat and compared.

The full method and every table are in [RESULTS.md](https://github.com/kyleparratt-98/foldback/blob/main/RESULTS.md), including the first version of foldback, which lost.

Related work: Lindenbauer et al., ["The Complexity Trap"](https://arxiv.org/abs/2508.21433) (2025), showed that dropping old tool output holds up against LLM summaries for coding agents.

## Licence

MIT
