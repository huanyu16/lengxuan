# Find the missing $600

One LongMemEval_S question asks how much the user raised across charity events. The top five conversations cover a &#36;5,000 bike ride and a &#36;250 walk. The first message in the **tenth** conversation starts with zero-waste living and mentions a &#36;600 yoga fundraiser for an animal shelter. Lengxuan includes that message and uses 268 fewer history tokens.

## Inspect one question

Follow the [setup guide](README.md) for the pinned dataset and local E5 files. From the repository root, run the following command.

```sh
python benchmarks/compare.py --data ../inputs/longmemeval_s_cleaned.json --e5 ../inputs/e5 --index 107
```

For question 107, look under `marked_turns`. Each row identifies an original position in the public dataset. Question, session and turn indices start at zero. Retrieval ranks start at one. A null rank means the session was unavailable at question time. To inspect the evidence locally, use `rows[index]["haystack_sessions"][session][turn]["content"]`.

| Evidence | Session | Turn | Rank | Top five | Lengxuan |
| --- | ---: | ---: | ---: | --- | --- |
| Bike ride | 46 | 2 | 1 | Included | Included |
| Walk | 18 | 2 | 3 | Included | Included |
| Yoga fundraiser | 41 | 0 | 10 | Missed | Included |
| **History tokens** | | | | **4,385** | **4,117** |

The archived answer rose from **&#36;5,250 to &#36;5,850**. Including the instructions and question, the full prompt went from 4,683 to 4,415 tokens. The [citation check](reader.md#eight-answers-that-used-new-evidence) locates the third quote in the yoga turn.

The script ranks visible sessions once, packs them with Lengxuan, then reconstructs the top-five baseline from the same ranking. It checks the baseline's actual JSON cost against the cap in the receipt. Only then does it consult the reference annotations. It prints positions, coverage flags and token counts. It never generates an answer.

## Two more questions worth trying

- **Index 72, model kits.** Change the argument to `--index 72`. Session 40, turn 0 ranks sixth. It mentions a tank diorama in a conversation about weathering techniques. Adding this turn brings marked coverage from four out of five turns to five out of five. The history shrinks from 4,275 to 4,256 tokens. The reader counted five kits instead of four across conversations spanning several days.
- **Index 89, baking.** Try `--index 89` and inspect `selected_turns.s22`. Both methods keep turn 6, a question about using sourdough. Only the baseline keeps turn 8, which describes actually trying a recipe on Tuesday. Turn 8 has no positive annotation here. Both methods deliver two of four marked turns, yet only the baseline answer passes in the [reader study](reader.md). A count of marked turns can miss a useful piece of evidence.

## Reproduce the paired table

```sh
python benchmarks/compare.py --data ../inputs/longmemeval_s_cleaned.json --e5 ../inputs/e5 --check
```

A gain means only Lengxuan delivered every marked turn from every reference session. A loss means only the top-five baseline did so. Both methods use the same four-channel session ranking. They differ in how far they look down the list and how they choose individual turns.

| Scorable questions | Count | Top five complete | Lengxuan complete | Gains | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| All answerable with complete annotations | 438 | 353 | 379 | 27 | 1 |
| Multiple reference sessions | 268 | 195 | 215 | 21 | 1 |
| Visible references span at least 24 hours | 180 | 154 | 166 | 13 | 1 |
| Official multi-session category | 111 | 86 | 99 | 13 | 0 |

These groups overlap. For abstention questions and cases with incomplete annotations, single-question mode returns null coverage. All 500 questions count toward cost. The JSON history was shorter on 486 and equal on 14. Total cost fell from 2,152,022 to 2,099,610 tokens. The [reader evaluation](reader.md) separately measures complete prompts and answers on 121 questions. Its prompt lengths include the question and instructions.
