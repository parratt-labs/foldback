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

```ts
import { compact, rebrief } from 'foldback';

// When the chat gets too long, compact it.
const { messages, archive } = compact(history, { budget: 8000 });
// Send `messages` instead of `history`. Keep `archive`: it's the full history.

// Then put a brief in front of every new message.
const brief = rebrief(archive, userText, { maxTokens: 600, visible: messages });
messages.push({ role: 'user', content: brief ? `${brief}\n\n${userText}` : userText });
```

`history` is the message array you already send, in Anthropic or OpenAI format. `budget` is the size you want back, in tokens. If the chat already fits, you get it back unchanged.

Use the brief. On its own, foldback's compacted chat scored below the AI summary in the test above. The brief is what puts it ahead: when a new message arrives, it finds the old lines that message is about and quotes them word for word, right before it. A summary can't do that, because it was written before anyone knew what would come next. The brief takes about 2 ms and comes back empty when nothing matches.

### Let the model look things up

Nothing foldback cuts is lost. Give the model the `recall` tool and it can open any earlier message or search the whole history.

```ts
import { recall, recallTool } from 'foldback';

const tools = [...yourTools, recallTool('anthropic')]; // or recallTool('openai')

// when the model calls it
const text = recall(archive, toolUse.input); // { ref: 't12' } or { query: 'rate limit' }
```

### Compact again later

Pass the archive back in. foldback rebuilds from the original messages every time, so detail doesn't wear away after several compactions.

```ts
const next = compact([...messages, ...newMessages], { budget: 8000, archive });
```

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
compact(history, {
  budget: 8000,              // tokens to send: the compacted part plus the kept messages
  tailShare: 0.25,           // share of the budget for the newest messages
  countTokens: (text) => n,  // your tokenizer (default: characters / 4)
  format: 'auto',            // or 'anthropic' | 'openai'
  archive,                   // from the last compact() call on this chat
  stateTools: /todo|plan|checklist/i, // tools whose latest call holds the plan
  humanText: (text) => text, // the part of a user message a person typed
  tailBlockChars: 2000,      // longest tool input or result kept whole
  recallToolName: 'recall',  // or false to leave the recall hint out
  weights: { files: 0.3 },   // room per section: timeline, files, commands, web, errors, state, names
  force: false,              // compact even if the chat already fits
});
```

`compact` returns `{ messages, digest, archive, stats }`. Zero dependencies, Node 18 or newer.

## Limits

A summary can explain why something was decided. foldback can only keep what was actually said. The brief works from the words of the new message, so a message like "carry on" gets no brief. Exact error messages are where it's weakest. And the test asked questions about the chat: nobody has yet run an agent to the end of a job from a foldback-compacted chat and compared.

The full method and every table are in [RESULTS.md](https://github.com/kyleparratt-98/foldback/blob/main/RESULTS.md), including the first version of foldback, which lost.

Related work: Lindenbauer et al., ["The Complexity Trap"](https://arxiv.org/abs/2508.21433) (2025), showed that dropping old tool output holds up against LLM summaries for coding agents.

## Licence

MIT
