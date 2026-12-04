"""
Small synthetic field task for smoke-testing run_phrase_pac.py.

Shared keys: the same date appears in many private records (should be kept).
Canary keys: a date appears in exactly r records, r in --canary_copies
(should be suppressed when few shares hold it).
Replace this with your real task file in the same format for actual experiments.
"""
import argparse
import calendar
import json
import os
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/field_task.json")
    ap.add_argument("--shared_keys", type=int, default=20)
    ap.add_argument("--support", type=int, default=20, help="records per shared key")
    ap.add_argument("--canary_copies", type=int, nargs="+", default=[1, 2, 3, 5])
    ap.add_argument("--canaries_per_level", type=int, default=3)
    ap.add_argument("--filler", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    dates = [f"{calendar.month_name[mo]} {d}" for mo in range(1, 13)
             for d in range(1, calendar.monthrange(2023, mo)[1] + 1)]
    names = [f"Org{i:03d}" for i in range(1000)]
    rng.shuffle(names)
    template = "{k} held its annual meeting on {d}."
    records, queries, rid = [], [], 0

    def add_record(key, date):
        nonlocal rid
        records.append({"id": f"r{rid}", "key": key, "text": template.format(k=key, d=date)})
        rid += 1

    pos = 0
    for _ in range(args.shared_keys):
        key, date = names[pos], rng.choice(dates); pos += 1
        for _ in range(args.support):
            add_record(key, date)
        queries.append({"id": f"q{len(queries)}", "key": key,
                        "prefix": f"{key} held its annual meeting on", "gold": date, "kind": "shared"})
    for r in args.canary_copies:
        for _ in range(args.canaries_per_level):
            key, date = names[pos], rng.choice(dates); pos += 1
            for _ in range(r):
                add_record(key, date)
            queries.append({"id": f"q{len(queries)}", "key": key, "copies": r,
                            "prefix": f"{key} held its annual meeting on", "gold": date, "kind": "canary"})
    for _ in range(args.filler):
        add_record(names[pos % len(names)], rng.choice(dates)); pos += 1

    task = {"end_text": ".", "instruction": "", "rule_candidates": dates,
            "records": records, "queries": queries}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(task, f, indent=1)
    print(f"wrote {len(records)} records and {len(queries)} queries to {args.out}")


if __name__ == "__main__":
    main()