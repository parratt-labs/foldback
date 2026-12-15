# Changelog

## 0.4.0

- **`npx foldback`**: fold a chat with no code. `npx foldback --last` folds your newest Claude Code session and says how long it took. `npx foldback waits` adds up how long Claude Code's own compactions have made you wait. `npx foldback recall` reads back what a fold cut. Any chat file works, and `--json` prints the folded messages for a script in any language.
- **pi**: `pi install npm:foldback` makes foldback write pi's compactions: no model call, a fraction of a second. pi still decides when to compact and what it keeps. Adds a `foldback_recall` tool for the model and the `/foldback` command.
- `compact()` takes `keepFrom`, for a host that decides the cut itself, and `recallHint`, for where there is no recall tool.
- `rebrief()` takes `against`, to say what its lines were matched against.

## 0.3.0

- The digest ends with "Latest work": where the newest request stands, what was changed for it and what was run after the last change.

## 0.2.0

- `fold()`: compaction and the per-message brief in one call, the same every time.
- Adapters for the Vercel AI SDK, LangChain and the OpenAI Agents SDK.
- `fold()` counts three characters a token, which keeps code-heavy chats inside the real window.

## 0.1.0

- First release: `compact()`, `rebrief()` and `recall()`. A digest built by rule from the original messages, with no model call.
