# foldback test results

The method and the full tables behind the numbers on the [main page](README.md), including the runs foldback lost. The test scripts are in `bench/`.

## How it compares with LLM compaction

Two tests. They do not say the same thing, so both are here. Method and limits are in [Benchmark](#benchmark).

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

150 compactions in 18 conversations, none of which were used to tune the defaults. foldback kept more than the LLM in 101 of the 138 compactions with enough items to score, and less in 25. The first version of the digest was mostly lists of names and scored 44.8% here; it then lost the first question test (see Benchmark). The rebuilt digest spends that room on lines of the conversation instead.

### What a model can answer from it

DeepSeek and Grok were asked questions about public Claude Code sessions that nothing in foldback was tuned on, and had to answer from each compacted version. 169 questions over 10 cases. Every version was held to the size of the LLM's: about 4,000 and 1,500 tokens on the 8 short cases (each model's own summary of a stretch of 49 thousand tokens), and 22,000 tokens on the 2 long ones (Claude Code's own compaction of 190 thousand).

| Questions answered correctly from | DeepSeek (`deepseek-flash`) | Grok (`grok-4.3`) |
|---|---|---|
| The LLM summary | 54% (92/169) | 46% (78/169) |
| The LLM summary, one question per request | 52% (88/169) | 44% (75/169) |
| foldback's digest alone | 49% (83/169) | 33% (56/169) |
| foldback's digest plus a brief for the question | 67% (114/169) | 56% (94/169) |

With a brief in front of each question, foldback answered more than the LLM summary on both models. Against the summary asked one question per request, which is the like-for-like control, foldback alone was right on 39 questions and the summary alone on 13 with DeepSeek (sign test p = 0.0004), and 41 against 22 with Grok (p = 0.02). It was level or ahead in every one of the 10 cases on DeepSeek and ahead in all 10 on Grok. The digest and the brief together were never larger than the summary.

Read alone, with no brief, the digest is not as good as a summary when room is tight: on the short cases it answered 44% against 52% on DeepSeek and 22% against 43% on Grok. With room it holds its own: on the long cases 69% against 63%, and 74% against 60%.

So: compact with `compact`, and put a `rebrief` in front of each new message. A brief is built from the words of the message, so it needs a message that says what it is about, as the test's questions do.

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

Five compactions is a small sample.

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

`bench/live.ts` asks models questions instead of counting names. For each case a model (`grok-4.3`) writes questions from the original text, each with a short answer and a quote that must be found in the original; questions whose quote is not there are dropped. DeepSeek and Grok then answer from each compacted version, and a judge (`grok-4.20-0309-non-reasoning`) that does not know which version an answer came from marks it against the reference. An answer of "unknown" is wrong. Only public transcripts are used.

The versions:

- **LLM summary**: the model's own summary of the stretch, or Claude Code's recorded compaction. All questions in one request.
- **LLM summary, one question per request**: the control for the brief, which also gets one request per question.
- **Digest alone**: foldback at the size of the LLM's version.
- **Digest plus a brief**: the digest at 60% of that size, plus a brief written from each question at up to 40%.

#### The verdict run: sessions nothing was tuned on

Five public sessions by three other authors (listed in `bench/fetch-public.ts`), cut into 8 short cases and 2 long ones. The totals are in [What a model can answer from it](#what-a-model-can-answer-from-it).

**Short cases.** 8 stretches of about 49,000 tokens. The model under test wrote the summary itself, which took 27 s (DeepSeek) and 26 s (Grok) at the median; foldback compacted the same stretch in 6 ms. 134 questions:

| Questions answered correctly from | DeepSeek (`deepseek-flash`) | Grok (`grok-4.3`) |
|---|---|---|
| The model's own summary | 52% (70/134) | 43% (57/134) |
| The model's own summary, one question per request | 51% (69/134) | 38% (51/134) |
| foldback digest alone | 44% (59/134) | 22% (30/134) |
| foldback digest plus a brief | 66% (89/134) | 49% (66/134) |
| Size in tokens: summary / digest alone / digest plus brief | 3,991 / 3,862 / 3,675 | 1,466 / 1,420 / 1,412 |

- Digest plus brief against the one-question control: only foldback right on 31 questions, only the summary on 11 (DeepSeek, sign test p = 0.003); 35 against 20 (Grok, p = 0.06).
- Digest alone against the summary: 15 against 26 (DeepSeek, p = 0.12); 8 against 35 (Grok, p < 0.001). At 1,420 tokens a digest has little room, and a summary packs more into it.
- By kind of question on DeepSeek (summary / digest alone / digest plus brief): requests 62% / 76% / 67%, files 70% / 48% / 85%, commands 17% / 35% / 61%, errors 72% / 28% / 61%, decisions 35% / 18% / 65%, state 54% / 50% / 57%. Error messages are the digest's weak spot, and the one kind where the summary stays ahead even of the brief.

**Long cases.** 2 compactions Claude Code recorded in one session: its own summary and the messages it kept (22,099 tokens, from about 190 thousand), against foldback at the same size. 35 questions:

| Questions answered correctly from | DeepSeek (`deepseek-flash`) | Grok (`grok-4.3`) |
|---|---|---|
| Claude Code's own compaction | 63% (22/35) | 60% (21/35) |
| Claude Code's own compaction, one question per request | 54% (19/35) | 69% (24/35) |
| foldback digest alone | 69% (24/35) | 74% (26/35) |
| foldback digest plus a brief | 71% (25/35) | 80% (28/35) |
| Size in tokens: compaction / digest alone / digest plus brief | 22,099 / 21,599 / 15,564 | 22,099 / 21,599 / 15,564 |

foldback is ahead in every row, and no gap here is beyond chance on 35 questions (digest plus brief against the control: 8 against 2, p = 0.11, and 6 against 2, p = 0.29).

```bash
DEEPSEEK_API_KEY=... XAI_API_KEY=... npm run bench:fresh
```

This sends those public sessions to the two providers. The run cost $4.26 of xAI credit and $0.29 of DeepSeek credit in December 2026. Replies are cached on disk, so a rerun is free; `--max-usd N` stops new requests at a spend of N dollars, and `--offline` sends nothing and reports what is missing from the cache.

The answers of every version to a question are marked in one request, each distinct answer once. An earlier pass marked each version on its own, and the judge then gave identical answers different marks in 3 of 29 cases.

A next-step test (does each version lead the model to propose what the session really did next?) is in the script behind `--arms next`. It gave no signal: 10 of the 11 pairs it judged scored zero for both versions. It is off by default.

#### The first run: the first version of the digest

The first version of the digest listed requests, files and names. It was tested on 13 cases from the [crispwisp](https://huggingface.co/datasets/crispwisp/wisp-claude-code-sessions) sessions, which then became the development set for the rebuild. These versions were also run: the full text, the last N tokens, nothing, and the digest with the `recall` tool.

**Recorded compactions.** The 5 compactions Claude Code recorded, against foldback at the same size (about 4,247 tokens, from a median of 174 thousand tokens of history). 81 questions:

| Questions answered correctly from | DeepSeek (`deepseek-flash`) | Grok (`grok-4.3`) |
|---|---|---|
| Claude Code's own compaction | 64% (52/81) | 68% (55/81) |
| foldback, first version, same size | 35% (28/81) | 25% (20/81) |
| foldback, first version, with the recall tool | 94% (76/81) | 43% (35/81) |
| The last N tokens, same size | 19% (15/81) | 19% (15/81) |
| Nothing (floor) | 0% (0/81) | 0% (0/81) |

**Windows.** 8 stretches of about 50,000 tokens. 133 questions:

| Questions answered correctly from | DeepSeek (`deepseek-flash`) | Grok (`grok-4.3`) |
|---|---|---|
| The full text (ceiling) | 95% (127/133) | 87% (116/133) |
| The model's own summary | 65% (87/133) | 43% (57/133) |
| foldback, first version, same size | 59% (78/133) | 26% (35/133) |
| foldback, first version, with the recall tool | 96% (128/133) | 53% (70/133) |
| The last N tokens, same size | 23% (31/133) | 9% (12/133) |
| Nothing (floor) | 0% (0/133) | 0% (0/133) |
| Size of the compacted versions, tokens | 4,340 | 1,604 |

- As something to read once, the first digest lost to the LLM's summary: it held the names and paths and few of the facts between them.
- With `recall`, a model that uses it does very well and one that stops looking early does not: DeepSeek made 25 to 37 lookups a case and got 94% to 96% right; Grok made about 10 and stayed at 43% to 53%. `recall` is not free: DeepSeek read back 16 to 21 thousand tokens a case.
- The `recall` version has not been rerun on the rebuilt digest.

```bash
DEEPSEEK_API_KEY=... XAI_API_KEY=... npm run bench:live
```

That run cost about $3.30 of xAI credit and $0.40 of DeepSeek credit.

#### Development checks

- `bench/presence.ts` (`npm run bench:presence`) reuses the questions of a live run (it reads the result file the run leaves in `bench/results`) and checks, with no model, whether each reference answer is present in what a reader would be given: word for word, or at least 80% of its words within 300 characters of each other. It is quick and free, and it is not the verdict. On the development cases it put the answers present at 70% / 55% / 68% for the LLM summary (windows at DeepSeek's size, windows at Grok's size, recorded compactions), 68% / 43% / 54% for the rebuilt digest alone, and 92% / 79% / 83% for the digest plus a brief.
- `bench/fit.ts` fits the line weights. For every line foldback could show, the label is whether the summary a model wrote of the same conversation reflects it; a logistic regression per kind of line learns which measurements predict that. It was run on the 38 compactions of the private tuning conversations (37,883 lines). Only the fitted numbers leave it.

### Limits

- The first test counts names and words, not understanding. The second asks questions, which is closer, but answering questions is still not finishing a task: no agent was run to the end of a job from a compacted context.
- An LLM summary reads better than a digest. It can say why something was decided; a rule can only keep what was said. The digest read alone on the short cases of the second test shows how much that matters when room is tight.
- The questions in the second test were written by a model, which will tend to ask about what a model finds worth keeping. That favours the LLM summary. The verdict run covers 10 cases from 5 public sessions by 3 authors, 169 questions, with one judge model. Its 2 long cases come from one session.
- In the second test the question stands in for the next message. A question names the thing it asks about, which suits a brief built from shared words. A real next message can be vaguer, and the brief then finds less.
- A brief is written for a message, so it helps when the next message says what it is about. A message like "carry on" gets no brief, and the digest has to do.
- The line weights were fitted on 4 conversations of one person's work.
- The LLM compaction in the recorded transcripts saw its own earlier summary plus the newer messages. foldback was given the full original history, which is how it is meant to be used (keep the archive).
- The private set is 22 conversations from one person's work. The defaults were tuned on 4 of them: the list settings against the first test, the line weights against whether the recorded summary reflects each line. Before any tuning, an untuned first version was run once on the whole set; after that, only the tuning conversations were looked at until the final run.
- The LLM time is the duration Claude Code recorded for compactions it ran when the context filled up. Compactions it had prepared in advance were recorded as near-instant and are left out of the time figures.
