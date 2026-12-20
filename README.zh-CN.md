# 棱选 · Lengxuan

[English](README.md) · [复现实验](benchmarks/README.md) · [查看作答评审](benchmarks/reader.md)

**把分散在不同时间、不同会话里的证据，放进同一份有限的上下文。** 棱选接收提问时间、问题和历史会话，返回可以交给回答模型的原话。另有一份清单，记录每句话从哪条会话取出、整包用了多少词元。

[虚构示例](examples/observatory.json)里，观星活动的站位在第一次对话，雨天备用日期在第六次。只取前五次会漏掉日期。棱选用 163 个词元保住了北露台和 6 月 19 日两条信息，低于原来的 186 个词元。提问以后才出现的更改不会入选。

## 本地试用

使用 Python 3.10 或更高版本。建议在独立虚拟环境中操作。

```sh
git clone https://github.com/huanyu16/lengxuan.git
cd lengxuan
python -m pip install .
lengxuan --ranked --receipt < examples/observatory.json
```

标准输出是给回答模型的 JSON，标准错误单独打印费用和来源。首次使用 tiktoken 时可能下载公开词表。准备好缓存后可以离线使用。程序不会调用回答模型，也不会上传对话。

```python
import json
from pathlib import Path
from lengxuan import canonical, pack

request = json.loads(Path("examples/observatory.json").read_text(encoding="utf-8"))
body, receipt = pack(**request, max_history=4096)
print(canonical(body))
print(receipt["spent"], receipt["selected"])
```

- **已有检索结果**时用 `pack` 或 `--ranked`。传入提问时已有的排序。
- **直接传未排序的会话**时用 `retrieve_and_pack`。无模型时采用三路 BM25，分别检索会话全文、用户发言合集和最相关的一条用户发言。
- **复现本次成绩**时按[四路检索说明](benchmarks/retrieval.md)安装 `.[e5]` 并下载两个指定文件，传入本地 E5 编码器。四路排序会增加语义检索。权重可以反复使用。

```python
import os
from lengxuan import load_e5, retrieve_and_pack

encoder = load_e5(os.environ["E5_DIR"])
body, receipt = retrieve_and_pack(**request, encoder=encoder)
```

## 选择规则与边界

先过滤提问当时和之后的会话与发言。原先的前五会话方案先选用户原话，再补相关回复，用它实际消耗的历史长度作为本题上限。棱选允许前十六份会话一起竞争，逐条考虑相关性、还没覆盖的词、相邻线索、重复程度和长度。两次选择的内层预算均为 4,096 个词元。

随后按会话排名和发言时间恢复显示顺序，连同日期、转义和 JSON 标点一起计量。超限时从最后入选的发言开始整条移除。默认使用本题前五方案的实际费用。传入正整数 `max_history` 或 `--max-history` 可进一步收紧上限。该费用只覆盖按 `canonical` 序列化的历史数组，采用 `o200k_base`。问题、系统提示、模型包装和输出另计。空数组也需要一个词元。

每条会话含 `id`、`at`、`turns`，每条发言含 `id`、`at`、`role`、`text`。角色限 `user` 和 `assistant`，时间精确到秒并带时区。同类标识符不能重复。调用方应先按权限隔离数据，提供当时能看到的版本。旧的建议、状态和授权需要重新核实。来源清单保留在本地即可。

## 怎么理解成绩

在 LongMemEval_S 英文公开开发集上，需要多份参考会话且标注完整的 268 道题中，前五方案把所有标注发言送齐了 195 道，棱选为 **215 道**。官方多会话题型中，有 111 道具备完整标注，送齐数从 86 提升到 **99**。这两组有重叠。[复现脚本](benchmarks/replay.py)从公开数据和本地模型重新计算。

在另一轮 121 道可答题的模型实验中，要求回答正确、依据适用、引文能定位，严格通过从 78 道增至 **91 道**，改善 15 道、退化 2 道。平均完整提示从 4,613.3 降至 4,497.3 个词元。十道缺少完整标注的题仍参加作答评审。[评审复算脚本](benchmarks/reader_scores.py)只重算既有公开题投票。限费方案是看过初试后的追加比较，读者和评审属于同一模型家族。

当前词法规则按英文设计。中文会话、真实用户是否采纳某个决定、跨模型泛化都需要单独验证。提交问题时请用虚构材料复现，避免贴出真实聊天记录。

[MIT 许可](LICENSE)。数据集和模型权重请从各自的原始来源获取。
