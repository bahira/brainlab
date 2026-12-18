#!/usr/bin/env python3
"""Synergy brainlab -> experiments dashboard: publish brainlab artifacts as feed entries.

brainlab keeps validated JSON artifacts (artifacts/*.json). The experiments dashboard reads
docs/feed.json (`experiments: [{id,title,domain,status,metric,detail,report,agent}]`).
This turns the latest artifact of each name into a feed-compatible fragment so the two
stay in sync without hand-copying numbers.

Usage: python export_feed.py [--out feed-brainlab.json]

The fragment is not merged automatically: experiments' feed validator requires every `agent`
to be declared and every `report` to exist under docs/, so declare a `brainlab` agent and
mirror docs/REPORT.md there before concatenating the entries into feed.json.
"""
import argparse
import json
import sys

import artifacts


def headline(results):
    """Pick a short, honest metric string from a results dict (first 3 scalar numbers)."""
    parts = [f"{k}={v}" for k, v in results.items() if isinstance(v, (int, float)) and not isinstance(v, bool)][:3]
    return ", ".join(parts) or "see artifact"


def entries():
    latest = {}
    for a in artifacts.load_all():  # sorted by timestamp, last wins
        latest[artifacts.slug(a.get("name", ""))] = a
    out = []
    for s, a in sorted(latest.items()):
        problems = artifacts.validate(a)
        out.append({
            "id": f"B-{s}"[:60],
            "title": f"brainlab: {a['name']}",
            "domain": "ml",
            "status": "done" if not problems else "needs-review",
            "metric": headline(a.get("results", {})),
            "detail": (a.get("notes") or "")[:400] + (f" [validation: {'; '.join(problems)}]" if problems else ""),
            "report": "https://github.com/bahira/brainlab/blob/main/docs/REPORT.md",
            "agent": "brainlab",
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    es = entries()
    out = json.dumps({"experiments": es}, indent=2, ensure_ascii=False)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(out + "\n")
        print(f"wrote {len(es)} entries to {a.out}")
    else:
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
