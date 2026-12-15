<p align="center">
  <img src="https://raw.githubusercontent.com/parratt-labs/foldback/main/docs/banner.png" width="840" alt="foldback. Instant chat compaction. No AI call. Remembers up to 30% more.">
</p>

<p align="center">
  <a href="#use-it"><b>Quickstart</b></a> ·
  <a href="#results"><b>Results</b></a> ·
  <a href="#in-pi"><b>pi</b></a> ·
  <a href="#in-an-agent-framework"><b>Adapters</b></a> ·
  <a href="#how-it-works"><b>How it works</b></a>
</p>

<p align="center">
  <a href="https://www.npmjs.com/package/foldback"><img alt="npm version" src="https://img.shields.io/npm/v/foldback?label=npm&amp;style=flat-square&amp;labelColor=eef2ff&amp;color=1f5eff"></a>
  <img alt="zero dependencies" src="https://img.shields.io/badge/dependencies-0-1f5eff?style=flat-square&amp;labelColor=eef2ff&amp;color=1f5eff">
  <img alt="TypeScript types included" src="https://img.shields.io/badge/types-TypeScript-1f5eff?style=flat-square&amp;labelColor=eef2ff&amp;color=1f5eff">
  <img alt="Node 18 or newer" src="https://img.shields.io/badge/node-18%2B-1f5eff?style=flat-square&amp;labelColor=eef2ff&amp;color=1f5eff">
  <a href="https://github.com/parratt-labs/foldback/blob/main/LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-1f5eff?style=flat-square&amp;labelColor=eef2ff&amp;color=1f5eff"></a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/parratt-labs/foldback/main/docs/numbers.png" width="840" alt="foldback compacts a long chat in 0.1 s, where an AI summary takes 153 s. No model call. Up to 30% more right answers than an AI-written summary. Nothing is deleted: recall reads back any line it folded.">
</p>

Long AI chats run out of room. The usual fix is the one Claude Code uses: it sends the whole conversation to the model and waits for a summary. On a long coding session that takes about two and a half minutes, and the summary still drops things you needed.

foldback does the same job with plain code. There's no model call, so it takes about a tenth of a second. Give it the same chat twice and you get the same result twice. The full history stays on the side, and anything it cuts can be read back later.

## Results

<p align="center">
  <img src="https://raw.githubusercontent.com/parratt-labs/foldback/main/docs/results-speed.png" width="840" alt="Time to compact a long coding chat, median of 150 real compactions: Claude Code's compaction takes 153 seconds, foldback takes 0.1 seconds, with no model call.">
</p>

Speed only matters if the important stuff survives, so we tested that too. We took coding sessions that other people have published, ones foldback was never tuned on, and squashed the older part of each. Then DeepSeek and Grok answered 169 questions that only the squashed part could answer, like "which file did we change?" or "what was the error?".

<p align="center">
  <img src="https://raw.githubusercontent.com/parratt-labs/foldback/main/docs/results-answers.png" width="840" alt="Questions answered right, 169 questions on public coding sessions. DeepSeek: foldback 67%, AI-written summary 52%. Grok: foldback 56%, AI-written summary 44%.">
</p>

That's 30% more right answers with DeepSeek and 25% more with Grok. foldback's version was never bigger than the summary it was up against.

## Use it

### Try it on a chat you already have

No install and no code. If you use Claude Code, this folds your newest session in the folder you are in (or, run from inside a session, that session), prints what the model would be sent, and tells you how long it took:

```bash
npx foldback --last
```

This one adds up how long Claude Code's own compactions have made you wait so far:

```bash
npx foldback waits
```

Any chat file works: a Claude Code transcript, or a JSON list of messages. `--json` prints the folded messages ready to send, so a script in any language can use foldback. Everything runs on your machine and nothing is sent anywhere.

```bash
npx foldback chat.json --budget 20000 --json > folded.json
```

### In pi

[pi](https://pi.dev) is a coding agent that lets a package write its compactions. One command, no code:

```bash
pi install npm:foldback
```

From then on, whenever pi compacts a session, on its own or with `/compact`, foldback writes the summary. It is built from the session's original messages in a fraction of a second, with no model call. pi still decides when to compact and which recent messages it keeps word for word.

The model gets a `foldback_recall` tool that reads back anything that was folded. A later compaction is built from the original messages again, never from the summary before it. Words typed after `/compact` bring in the old lines that match them.

`/foldback off` hands compaction back to pi's model for the session, `/foldback on` takes it again, and `/foldback` says what the last one did. If foldback can't make a digest, pi's own compaction runs as before. The digest gets 8% of the model's window, between 3,000 and 16,000 tokens; set `FOLDBACK_BUDGET` to choose the size yourself.

To try it for one run without installing: `pi -e npm:foldback`. Tested inside pi 1.10.

### In your code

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

Each request keeps its own words, with the tool calls and replies that mattered underneath. A tag like `[m69.0]` points at the original message, which `recall` can open.

`parseClaudeCode` reads the one file you give it. When Claude Code has carried a session over into a new file, `npx foldback` follows it back through the earlier files and folds the whole chat.

## How it works

foldback splits the chat into requests and the work that followed each one. It breaks that work into lines: what was asked, the assistant's notes, each tool call with the bit of output that mattered, and the final reply. Every line gets a score from about fifty simple measurements, such as whether it holds a file path or an error, or how often its words come up again later. The weights behind the score were fitted once on real compactions and ship as plain numbers in `src/weights.ts`. Nothing is learned while it runs.

The best lines fill the space you give it. A quarter of that space goes to the newest messages, kept word for word, and a tool result never gets split from the call that made it.

## What the digest keeps

The older part of the chat becomes one digest. Each tool result in it is cut down to the part that tells: a file that was read comes down to the line that mattered, a test log to its error or its summary. When room runs short, the lines worth least for their length are left out first. Tags like `[m16.0]` point at the originals, and `recall` can open or search everything that was cut.

The digest is made of these parts, and leaves out any the chat has nothing for:

| Part | What it holds |
|---|---|
| Timeline | Each request in the person's own words, then the assistant's notes, its tool calls with what came back, and its closing reply |
| Files | Each file touched and how: written, edited, read, searched or used in a command, with the names it defines |
| Commands | The commands that were run, how often, and how many failed |
| Web | The addresses that were fetched or searched |
| Errors | Tool calls that failed. The ones never fixed come first, and a few that later worked are kept and marked |
| State | The latest todo list or plan |
| Names | Code names from the chat that the rest of the digest doesn't already show |
| Latest work | Where the latest request stands: its file changes that still stand, and what was run after the last one, with the result |

The newest messages follow the digest word for word.

Here is the whole digest of [this example chat](https://github.com/parratt-labs/foldback/blob/main/docs/example-chat.json), 38 messages compacted with `budget: 1700`. The chat is short so the digest fits on one screen. A test rebuilds the digest from the chat, so it always matches what this version makes.

<details>
<summary><b>The example digest</b></summary>

<!-- example digest: test/readme-example.test.ts checks this is what compact() makes -->
```text
<foldback v="1" covered="38" tail="9">
Digest of the conversation so far, built by rule from the original messages (no model wrote it). Refs in brackets point at the originals: [t12] is a whole turn, [m340] a message, [m340.2] one block. To read one in full, or to search everything that was cut, call the `recall` tool. The most recent messages follow this digest word for word.

## Timeline
Oldest first, in the original words: `>` a tool call (→ what came back, ✗ it failed), `~` a note of the assistant, `=` its closing reply, `|` more from the person.
[t1] USER: The CSV export times out for big accounts. Account 7 has about 40k invoices and gets a 504 every time. Find out why and fix it, and keep the export tests passing.
  ~ I'll find the export code first.
  > TodoWrite [>] Find the CSV export code (0/4 done)
  > Grep /home/dev/invoices · def export_csv · content → app/routes/export.py:14:def export_csv(account_id):
  > Read app/routes/export.py → 15 invoices = Invoice.query.filter_by(account_id=account_id).all() [m4.0]
  > Read app/models.py → 22 items = db.relationship("LineItem", back_populates="invoice") [m6.0]
  ~ Found it: export_csv runs one LineItem query per invoice, and inv.customer is lazy-loaded on top, so 40k invoices cost about 80k queries. Reproducing it before changing anything.
  > TodoWrite [>] Reproduce the timeout with a big account (1/4 done)
  > $ python scripts/seed.py --account 7 --invoices 40000 && time curl -s -o /dev/null -w '%{http_code}\n' localhost:5000/accounts/7/invoices.csv  # Seed a big account and time the export → seeding account 7: 40000 invoices, 118342 line items / done in 41.8s / 504 / real 0m30.04s / user 0m0.01s / sys 0m0.01s
  ~ 504 after 30 s, the gateway timeout. Checking how SQLAlchemy eager-loads a one-to-many collection.
  > TodoWrite [>] Fix the slow queries (2/4 done)
  > WebFetch https://docs.sqlalchemy.org/en/20/orm/queryguide/relationships.html · How do selectinload and joinedload differ, and which suits a one-to-many collection? → joinedload adds a LEFT OUTER JOIN to the main query and loads the related rows in the same result. selectinload emits a second SELECT that loads the related rows for all… [m10.1]
  ~ selectinload for the line items, joinedload for the customer.
  > edit app/routes/export.py: invoices = ( ⏎ Invoice.query.filter_by(account_id=account_id) ⏎ .options(joinedload(Invoice.customer), selectinload(Invoice.items)) ⏎ .all()
  > edit app/routes/export.py: writer.writerow([inv.number, inv.issued_on, inv.customer.name, inv.total, len(inv.items)])
  > $ python -m pytest tests/test_export.py -q  # Run the export tests ✗ E NameError: name 'joinedload' is not defined [m16.0]
  ~ The import is missing.
  > edit app/routes/export.py: from sqlalchemy.orm import joinedload, selectinload ⏎ from app.models import Invoice
  > $ python -m pytest tests/test_export.py -q  # Run the export tests → .... [100%] / 4 passed in 0.44s
  > TodoWrite [>] Run the export tests (3/4 done)
  > $ time curl -s -o /dev/null -w '%{http_code}\n' localhost:5000/accounts/7/invoices.csv  # Time the big export again → 200 / real 0m2.31s / user 0m0.01s / sys 0m0.01s
  > TodoWrite all 4 done
[t2] USER: Nice. Can you also stream the file instead of building it all in memory? Some accounts will get a lot bigger.
  ~ Streaming it in chunks of about 64 KB.

## Files
w written, e edited, r read, s searched, x used in a command; @ last turn; (names defined)
root: /home/dev/invoices/
app/routes/export.py e4 r @t2 (rows)
tests/test_export.py x2 @t1
app/models.py r @t1
scripts/seed.py x @t1
/home/dev/invoices s @t1

## Commands
run from: /home/dev/invoices ×4
python ×2 (1 failed) @t1: python -m pytest tests/test_export.py -q
(+2 more commands)

## Web
https://docs.sqlalchemy.org/en/20/orm/queryguide/relationships.html @t1

## Errors
@t1 Bash python: E NameError: name 'joinedload' is not defined [m16.0] (later succeeded)

## State
TodoWrite @t1 [m23.0]:
[x] Find the CSV export code
[x] Reproduce the timeout with a big account
[x] Fix the slow queries
[x] Run the export tests

## Names
stream_with_context, invoice_id

## Latest work
Request [t2], oldest first.
Changed:
  edit app/routes/export.py: def rows(): ⏎ buf = io.StringIO() ⏎ writer = csv.writer(buf) ⏎ if buf.tell() > 64_000: ⏎ yield buf.getvalue() ⏎ buf.seek(0) ⏎ buf.truncate(0) ⏎ yield buf.getvalue() (+1 lines)
  edit app/routes/export.py: from flask import Blueprint, Response, stream_with_contex…
  write tests/test_export_stream.py: from tests.helpers import seed_invoices ⏎ def test_export_is_streamed(client, account): ⏎ seed_invoices(account, 5_000) ⏎ resp = client.get(f"/accounts/{account}/invoices.csv") ⏎ assert resp.status_code == 200 ⏎ assert resp.is_streamed (+1 lines)
Run after the last change:
  $ python -m pytest tests/test_export.py tests/test_export_stream.py -q → ..... [100%] / 5 passed in 1.93s
  $ curl -s -o /dev/null -w 'first byte %{time_starttransfer}s, total %{time_total}s\n' localhost:5000/accounts/7/invoices.csv → first byte 0.41s, total 2.08s
</foldback>
```

</details>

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
  recallToolName: 'recall',  // or false: no recall hint and no [m69.0] tags
  recallHint: 'run ...',     // how to open a tag where there is no recall tool, in place of "call the `recall` tool"
  weights: { files: 0.3 },   // room per section: timeline, files, commands, web, errors, state, names, work
  force: false,              // compact even if the chat already fits
  keepFrom: 120,             // you decide the cut: fold what is before this message, give the rest back untouched; budget is then the digest's size
});
```

`fold` returns `{ messages, archive, compacted, tokens, sources }` and `compact` returns `{ messages, digest, archive, stats }`. The adapters take the same options as `fold`, except `format` and `briefPlacement`, which they set themselves. The core has zero dependencies and runs on Node 18 or newer. Each adapter uses the framework you already have installed.

## Licence

MIT
