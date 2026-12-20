"""Rebuild correctness and error counts for all six configurations from grouped records."""
from collections import Counter
from csv import DictReader
from math import isclose
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent

def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(DictReader(f))

def check(ok, message):
    if not ok:
        raise ValueError(message)

def summarize(rows, model):
    counts = Counter()
    for row in rows:
        label = row[model + "_status"]
        kind = row["expected_type"]
        n = int(row["count"])
        check(kind in {"review", "numeric"} and n > 0, row)
        allowed = {"false_auto"} if kind == "review" else {"wrong_value", "unnecessary_review"}
        check(label in allowed | {"ok", "invalid"}, (model, label, kind))
        counts["n"] += n
        counts[kind + "_n"] += n
        counts["valid"] += n * (label != "invalid")
        counts["n_mae"] += n * (kind == "numeric" and label in {"ok", "wrong_value"})
        counts[{"unnecessary_review": "abstain", "wrong_value": "wrong"}.get(label, label)] += n
        if label == "ok":
            counts["rev_ok" if kind == "review" else "num_ok"] += n
    return counts

def main():
    patterns, summary, scenarios, pairs = map(read, ["patterns.csv", "metrics.csv", "scenarios.csv", "paired.csv"])
    models = list(json.loads((ROOT/"experiment.json").read_text(encoding="utf-8"))["variants"])
    check(len(models)==6 and len(summary)==12 and len(scenarios)==120 and len(pairs)==30, "Unexpected table size")
    for split, total in [("test", 2000), ("stress", 800)]:
        selected = [r for r in patterns if r["split"] == split]
        check(sum(int(r["count"]) for r in selected)==total, split)
        for r in summary + scenarios:
            if r["split"] != split:
                continue
            subset = [x for x in selected if "kind" not in r or x["kind"] == r["kind"]]
            c = summarize(subset, r["model"])
            for key in ("n", "ok", "valid", "numeric_n", "review_n", "num_ok", "rev_ok", "false_auto", "abstain", "wrong", "invalid", "n_mae"):
                check(c[key] == int(r[key]), (split, r["model"], r.get("kind"), key))
            check(isclose(c["ok"]/c["n"], float(r["exact_match"])), r)
            if c["n_mae"]:
                check(isclose(int(r["abs_wh"])/c["n_mae"]/1000, float(r["mae_kwh"])), r)
            else:
                check(not r["mae_kwh"], r)
        for r in pairs:
            if r["split"] != split:
                continue
            counts = Counter()
            for x in selected:
                a = x[r["reference"]+"_status"] == "ok"
                b = x[r["candidate"]+"_status"] == "ok"
                counts[("both" if b else "losses") if a else ("wins" if b else "neither")] += int(x["count"])
            for key in ("wins", "losses", "both", "neither"):
                check(counts[key] == int(r[key]), (r, key))
            diff = (counts["wins"] - counts["losses"]) / total
            check(isclose(diff, float(r["delta"])), r)
            check(float(r["lo"]) <= diff <= float(r["hi"]), r)
        print(f"{split} · {total} records · 6 configurations · 15 comparisons verified.")
    print("Aggregate checks passed. Raw generations, confidence limits and common-subset MAE are outside these checks.")

if __name__ == "__main__":
    main()
