# What did a reader do with this context?

The [retrieval replay](README.md) can test coverage without an answering model. We also ran a separate English question-answering experiment on the 121 answerable questions in the official LongMemEval_S multi-session category. The 12 abstention questions in that category were excluded. Ten of the 121 lacked complete turn annotations, so coverage uses 111 questions while answer scoring uses 121.

Run `python benchmarks/reader_scores.py` to recount the [historical votes](reader_votes.csv). This is an audit of existing judgments. The script makes no model calls. Each CSV row is one public question index (zero-based), method, reference time group, validity, refusal, quote counts, two pairs of votes and prompt length. It contains no conversation text.

| Method | Correct / 121 | Correct and grounded / 121 | Strict on spans ≥24h / 81 | Mean prompt tokens |
| --- | ---: | ---: | ---: | ---: |
| BM25, top 5 | 78 | 72 | 51 | 4,624.0 |
| Four channels, top 5 | 89 | 78 | 52 | 4,613.3 |
| Four channels, top 16 before JSON trim | 96 | 86 | 54 | 4,845.5 |
| **Four channels, top 16 with per-question trim** | **97** | **91** | **59** | **4,497.3** |

The first two methods retain user turns first, then fill remaining space with relevant assistant replies. The last two use the same greedy turn selection. Only the last method applies the serialized-history cap. Prompt lengths count the submitted task text with `o200k_base`, excluding service-side overhead and generated tokens.

## Protocol and limitations

- The answerer and both grading passes used GPT-6.3 Astra at high reasoning effort in separate contexts. No tools, conversation memory, or external facts were supplied. A shared model family can make correlated mistakes.
- The answerer received the question, time and partial historical sessions. It had to distinguish events from repeated mentions, preserve relevant dates and quantities, and give a short answer with verbatim supporting substrings. Insufficient evidence required abstention.
- Graders saw anonymous answers, the public reference and up to two possible source locations per quote with local context. Correctness and evidentiary support were judged separately. Each vote was yes (1), no (0) or uncertain (−1). Identical answer-and-evidence records reused their votes.
- A strict pass required a valid, non-refused answer, agreement on both dimensions, at least one quote and every quote located exactly. Disagreement did not earn a pass. This custom measure differs from the official leaderboard score.
- Relative to the four-channel top-five baseline, the trimmed method gained 15 strict passes and lost two. It missed one baking event in one case. In a lodging comparison one grader did not accept the approximate amount. The trimmed variant was evaluated after examining the wider run. Its gain over that run includes changes in quotation quality and judgment uncertainty. It cannot establish that shortening context improves reasoning in general.

This benchmark measures English assistant behavior on a previously inspected dataset. It provides no evidence that a real person changed a decision, that a retrieved instruction remains authorized, or that these scores transfer to another language or reader.

## Eight answers that used new evidence

We inspected all 15 questions that changed from a strict miss to a strict pass. Eight also changed from incomplete to complete marked coverage. In each of those eight, at least one verbatim quote in the archived answer came from a newly delivered, marked turn outside the top five. For example, the yoga fundraiser appears in the third quotation for question 107.

| Question index | New session rank | Source position | Quote number in the answer |
| ---: | ---: | --- | ---: |
| 72 | 6 | `s40t0` | 5 |
| 81 | 6 | `s29t0` | 4 |
| 99 | 6 | `s6t0` | 3 |
| 107 | 10 | `s41t0` | 3 |
| 110 | 15 | `s13t0` | 3 |
| 114 | 7 | `s20t0` | 3 |
| 119 | 6 | `s11t0` | 2 |
| 208 | 6 | `s10t0` | 2 |

Use the [same public files](README.md) as the paired replay. The question, session and turn positions start at zero. Quote numbers and session ranks start at one.

```sh
python benchmarks/citations.py --data ../inputs/longmemeval_s_cleaned.json --e5 ../inputs/e5
```

The script replays both selectors on all 15 gains. It identifies the eight coverage changes and checks each [archived fingerprint](citations.csv) against the delivered text. Each range starts at a zero-based Unicode character offset and ends just before the end offset. The SHA-256 value covers the selected substring encoded as UTF-8. Each substring must match exactly one delivered turn.

This check verifies that the spans recorded during the answer audit exist in the newly delivered evidence. It relies on the saved fingerprints and votes. It cannot reconstruct the original model responses or establish that removing one quote would independently change an answer.
