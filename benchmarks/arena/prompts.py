"""File-based reader and grading replay. No model calls or network requests."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

from lengxuan import canonical

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ballot import PROMPT, RUBRIC, batches, marks, packet
from project import indices, replay

ORDER = ("graph", "mem", "lx", "memlx")


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def save(path, text):
    with path.open("xb") as f:
        f.write(text.encode("utf-8"))


def readers(bodies, out):
    """No method names in model inputs. One prompt per distinct body."""
    rows = []
    for file in sorted(bodies.glob("*.json")):
        index, method = file.stem.split("-")
        body = load(file)
        if method not in ORDER or set(body) != {"time", "question", "context"}:
            raise ValueError("Expected the output of rebuild.py --bodies")
        rows.append(dict(index=int(index), method=method, body_sha256=digest(body)))
    if len({(r["index"], r["method"]) for r in rows}) != 484 or len(rows) != 484:
        raise ValueError("Expected 484 distinct question and method pairs")
    out.mkdir()
    by_hash = {}
    for r in rows:
        path = bodies / f"{r['index']:03d}-{r['method']}.json"
        body = load(path)
        key = digest(body)
        if key != r["body_sha256"]:
            raise ValueError("Body changed")
        if key not in by_hash:
            save(out / f"{key}.txt", PROMPT + canonical(body))
            by_hash[key] = True
    save(out / "keys.json", canonical(rows))


def graders(bodies, reader_dir, replies, data, out):
    # Collect the entire set before opening the reference file.
    ready = {}
    for r in load(reader_dir / "keys.json"):
        i, m, k = r["index"], r["method"], r["body_sha256"]
        body = load(bodies / f"{i:03d}-{m}.json")
        if (
            digest(body) != k
            or (reader_dir / f"{k}.txt").read_bytes() != (PROMPT + canonical(body)).encode()
        ):
            raise ValueError("Body and submitted prompt differ")
        ready[i, m] = body, dict(text=(replies / f"{k}.txt").read_text(encoding="utf-8"))
    if len(ready) != 484:
        raise ValueError("Incomplete answer set")
    raw = replay.read_rows(data)
    groups, packets, records = {}, {}, []
    for i in indices(raw):
        group = groups[i] = []
        for m in ORDER:
            body, reply = ready[i, m]
            if raw[i]["question"] != body["question"]:
                raise ValueError("Question mismatch")
            payload, info = packet(body, reply, raw[i]["answer"])
            key = digest(payload)
            packets[key] = payload
            if key not in group:
                group.append(key)
            records.append(
                dict(index=i, method=m, body_sha256=digest(body), packet_sha256=key, **info)
            )
    out.mkdir()
    order = {}
    for vote in range(2):
        for j, keys in enumerate(batches(groups, vote)):
            payload = [dict(row=n + 1, **packets[key]) for n, key in enumerate(keys)]
            prompt = RUBRIC + canonical(payload)
            name = f"{vote + 1}-{j:03d}-{digest(prompt)}"
            order[name] = keys
            save(out / f"{name}.txt", prompt)
    save(out / "keys.json", canonical(dict(records=records, order=order)))


def collect(grader_dir, replies, out):
    plan = load(grader_dir / "keys.json")
    votes = {}
    for name, keys in plan["order"].items():
        text = (grader_dir / f"{name}.txt").read_text(encoding="utf-8")
        if digest(text) != name.rsplit("-", 1)[-1]:
            raise ValueError("Grading prompt changed")
        rec = dict(text=(replies / f"{name}.txt").read_text(encoding="utf-8"))
        parsed = marks(rec, len(keys))
        if parsed is None:
            raise ValueError(f"Unparseable ballot {name}")
        for k, v in zip(keys, parsed, strict=True):
            votes[name[0], k] = v
    rows = []
    for r in plan["records"]:
        k = r["packet_sha256"]
        c1, g1 = votes["1", k]
        c2, g2 = votes["2", k]
        rows.append(dict(**r, correct_1=c1, grounded_1=g1, correct_2=c2, grounded_2=g2))
    with out.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["index"], r["method"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for func, fields in [
        (readers, ("bodies", "out")),
        (graders, ("bodies", "reader_dir", "replies", "data", "out")),
        (collect, ("grader_dir", "replies", "out")),
    ]:
        p = sub.add_parser(func.__name__)
        p.set_defaults(func=func)
        for field in fields:
            p.add_argument("--" + field.replace("_", "-"), type=Path, required=True)
    args = vars(parser.parse_args())
    args.pop("func")(**args)


if __name__ == "__main__":
    main()
