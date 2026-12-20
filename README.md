# Lengxuan · 棱选

[中文介绍](README.zh-CN.md) · [Quickstart](#try-it-in-a-minute) · [Compare Mem0, Graphiti & Lengxuan](benchmarks/arena/README.md) · [Download](https://github.com/huanyu16/lengxuan/releases/latest)

**Find the one conversation your AI would have left out.** Lengxuan is a local Python library and CLI that selects evidence from personal chat history before an AI answers. Plug it into an existing memory system or use the built-in retriever.

**Mem0 found both source messages. Neither made it into the prompt.** In one public test, the user asked how many fish they had across two tanks. The inventories were buried in chats about aquarium plants. Mem0 returned those turns at ranks 23 and 43. Filling the prompt in hit order left both out. With the same Mem0 results, we reopened the matching conversations and let Lengxuan choose the turns. The same model went from “insufficient” to **16 + 1 = 17 fish**, with both sources. Both histories used **exactly 4,082 tokens**. [Inspect case 103](benchmarks/arena/README.md#three-questions-to-inspect).

## Mem0, Graphiti and Lengxuan under one budget

We gave GPT-6.3 Astra high the same 121 English multi-session questions from LongMemEval_S. Every history had a **4,096-token ceiling** including roles, dates and JSON. A strict pass requires a correct answer, exact quotes and two votes confirming support.

| What the reader got | Correct / 121 | Strict passes / 121 | All marked turns / 111 | Mean history tokens ↓ |
| --- | ---: | ---: | ---: | ---: |
| [Graphiti 1.0.1](benchmarks/arena/graphiti.md) · episode BM25 | 69 | 64 (52.9%) | 63 | 4,085 |
| [Mem0 OSS 2.2.1](benchmarks/arena/mem0.md) · raw turns | 79 | 69 (57.0%) | 69 | 4,088 |
| **Lengxuan** · standalone | 96 | **87 (71.9%)** | **98** | 3,949 |
| **Mem0 + parent sessions + Lengxuan** | **97** | **90 (74.4%)** | 97 | **3,947** |
| Zep Cloud | Untested | — | — | — |

**Why pick turns after search?** Lengxuan delivered all marked turns on 29 more questions than Mem0. **In 28 of those 29, Mem0 had already found every marked turn.** On 17 of those 28, the reader also went from a strict miss to a pass.

**Where did we gain?** On the 46 questions with at least three reference conversations, standalone Lengxuan passed **30**, Mem0 passed **17** and Graphiti passed **14**. Across all 121, Lengxuan gained 22 passes and lost four against Mem0. The combined setup gained 22 and lost one. Its three-pass edge over standalone Lengxuan is inconclusive.

We tested original turns with local open-source indexes. [Graphiti](https://github.com/getzep/graphiti) is Zep’s open-source engine. This row covers episode search only. The comparison excludes hosted memory services, fact extraction and graph traversal. The combined setup reads additional parent text. This is our own study on a development split. Ten questions lack complete turn annotations.

[See the paired intervals, losses and protocol](benchmarks/arena/README.md) · [Audit every vote](benchmarks/arena/results.csv) · [Rebuild all 484 inputs](benchmarks/arena/README.md#rebuild-the-inputs-locally)

## The missing $600

In our earlier top-five experiment, someone asked how much they had raised across all their charity events. The five highest-ranked conversations covered a bike ride and a walk. The AI added them up correctly and still came up short.

The missing fundraiser was a yoga class for an animal shelter. The user had mentioned it in passing while asking about **zero-waste living**. That conversation ranked **tenth**.

[![LongMemEval_S case 107. The top five included $5,000 and $250. Lengxuan also found $600 in the tenth conversation. The answer changed from $5,250 to $5,850 while the prompt shrank from 4,683 to 4,415 tokens.](docs/fundraiser.svg)](benchmarks/compare.md)

Same question, same session ranking, same answering model. Lengxuan brought the missing line into view. The model cited all three events. Its answer went from **&#36;5,250 to &#36;5,850** with **268 fewer prompt tokens**. [Inspect this public benchmark case](benchmarks/compare.md).

## Why we built Lengxuan

Imagine promising a client that a public demo will use only synthetic data. A week later, you move the demo to Friday. When you ask your agent to prepare Friday’s demo, five conversations about the new date won't tell it what you promised the client.

We want a personal AI that needs fewer reminders the longer you work together. **Once the agent knows the date, can it spend its next 100 tokens on the promise?**

- **Search wider than you send.** Take up to 16 ranked conversations. Select individual user and assistant turns across them. A useful line deep in the results can win a place without bringing the entire conversation along.
- **Reconsider after every pick.** Reward question terms still missing, useful neighboring turns and evidence from other sessions. Repeated wording earns less space. A strong match in a lower-ranked session still gets a chance.
- **Make the budget real.** Build a top-five comparison for the same question. Count the serialized history down to dates, roles and JSON punctuation. Trim whole turns until the new history fits that cost or a tighter limit you set.
- **Keep the trail.** Filter by the question time and return the original wording, speaker and a separate receipt of source IDs. You can check what the agent saw before it made a recommendation.

## What changed with the same retriever?

This earlier experiment used the cost of each question’s top-five history as the ceiling for the final trim. That allowed some histories to exceed 4,096 serialized tokens. **Every one of the 121 prompts got shorter than its four-channel top-five counterpart.** In our English [LongMemEval_S](benchmarks/README.md) reader study, 15 questions improved and two regressed. Strict passes rose from **64.5% to 75.2%**.

| Context given to the same reader | Correct / 121 | Correct with supporting quotes / 121 | Mean prompt tokens ↓ |
| --- | ---: | ---: | ---: |
| BM25 · top 5 | 78 | 72 | 4,624 |
| Four channels · top 5 | 89 | 78 | 4,613 |
| Four channels · top 16 before final trim | 96 | 86 | 4,846 |
| **Lengxuan · top 16 with per-question cap** | **97** | **91** | **4,497** |

**Did the model use the extra evidence?** In eight of those 15 wins, the history went from incomplete to complete. In all eight, the answer quoted a newly included turn from a conversation ranked sixth to fifteenth. [Check the eight citations](benchmarks/reader.md#eight-answers-that-used-new-evidence).

On the **81 questions spanning at least a day**, strict passes went from 52 to 59. Two model votes had to agree on correctness and support, and every quote had to be found verbatim. The reader and judges used the same model family. This was an exploratory follow-up on a development set. [Read the grading protocol and inspect the votes](benchmarks/reader.md).

### Did the evidence actually reach the reader?

We also measured selection on its own. A question counts only when **every marked turn in every required conversation** reaches the reader. Both methods start from the same four-channel ranking.

| Questions with complete annotations | Top 5 | Lengxuan | Gained / lost |
| --- | ---: | ---: | ---: |
| Multiple reference conversations | 195/268 | **215/268** | 21 / 1 |
| References at least 24 hours apart | 154/180 | **166/180** | 13 / 1 |
| Official multi-session category | 86/111 | **99/111** | 13 / 0 |

Across all 500 questions, serialized histories were **shorter on 486, equal on 14, longer on zero**. The rows overlap. Ten of the 121 reader questions lacked complete turn annotations. [Run both selectors side by side](benchmarks/compare.md).

One miss still matters. In [case 89](benchmarks/compare.md), Lengxuan kept the question about trying sourdough but dropped the follow-up reporting a failed attempt. The model counted three baking attempts instead of four. That is exactly the kind of distinction we want personal memory to preserve.

## Try it in a minute

Use Python 3.10+ in a fresh environment. This example runs without an embedding model or an LLM key.

```sh
git clone https://github.com/huanyu16/lengxuan.git
cd lengxuan
python -m pip install .
lengxuan --ranked --receipt < examples/observatory.json
```

The [synthetic example](examples/observatory.json) hides the venue in the first conversation and the backup date in the sixth. Look for **north terrace** and **June 19** in the output. Both fit in **163 of 186 tokens**. A later revision stays out. The receipt goes to stderr.

```python
import json
from pathlib import Path
from lengxuan import canonical, pack

request = json.loads(Path("examples/observatory.json").read_text(encoding="utf-8"))
body, receipt = pack(**request, max_history=4096)
print(canonical(body))          # Send this to your reader
print(receipt["spent"])         # 163
print(receipt["selected"][-1])  # {'session_id': 's6', 'turn_ids': ['u6', 'a6']}
```

| Your starting point | CLI | Python |
| --- | --- | --- |
| Already ranked history | `--ranked` | `pack(**request)` |
| Unranked history, three lexical channels | No flags | `retrieve_and_pack(**request)` |
| **Measured four-channel setup** | `--e5 "$E5_DIR"` | `retrieve_and_pack(**request, encoder=load_e5(path))` |

[Set up local E5](benchmarks/retrieval.md) · [Input format, token accounting and privacy](docs/integration.md) · [See the paired evidence](benchmarks/compare.md)

Lengxuan runs locally. The tokenizer may download its public vocabulary on first use. The lexical rules target English. We still need independent tests in other languages and on real personal decisions.

## Help us find the next missing detail

If you want your agent to remember the things you mention in passing, **star Lengxuan**. If it drops something important, [open an issue with a fictional example](https://github.com/huanyu16/lengxuan/issues/new). Give us the question, the turn that mattered and the budget. Please keep private chats private.

[MIT License](LICENSE) · [LongMemEval](https://github.com/xiaowu0162/LongMemEval) · [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)
