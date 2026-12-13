"""Generate REPORT.md from artifacts/."""
import argparse, json, sys
from pathlib import Path

import artifacts

def fmt(v):
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, float)):
        return f"{v:.4g}"
    if isinstance(v, str):
        return v
    return json.dumps(v, default=str, sort_keys=True)

def rows(d, prefix=""):
    out = []
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.extend(rows(v, key + "."))
        else:
            out.append((key, fmt(v)))
    return out

def table(d):
    if not d:
        return "_none_\n"
    lines = ["| key | value |", "|---|---|"]
    lines += [f"| `{k}` | {v} |" for k, v in rows(d)]
    return "\n".join(lines) + "\n"

def section(a):
    s = f"## {a.get('name', '?')}\n\n"
    if a.get("notes"):
        s += f"{a['notes']}\n\n"
    s += "### results\n\n" + table(a.get("results") or {})
    s += "\n### controls\n\n" + table(a.get("controls") or {})
    s += f"\n_git head: {a.get('git_head') or 'unknown'} · {a.get('timestamp', '?')}_\n"
    return s

def render(items):
    good = [(a, artifacts.validate(a)) for a in items]
    bad = [(a, v) for a, v in good if v]
    ok = [a for a, v in good if not v]
    doc = "# Report\n\n"
    doc += f"Generated from {len(items)} artifact(s): {len(ok)} valid, {len(bad)} invalid.\n\n"
    if not items:
        doc += "No artifacts found.\n"
    for a in ok:
        doc += section(a) + "\n"
    if bad:
        doc += "## INVALID\n\n"
        for a, v in bad:
            doc += f"### {a.get('name', '?')} ({a.get('timestamp', '?')})\n\n"
            doc += "".join(f"- {x}\n" for x in v) + "\n"
    return doc, bad

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="REPORT.md")
    a = ap.parse_args(argv)
    items = artifacts.load_all()
    doc, bad = render(items)
    for art, violations in bad:
        for v in violations:
            print(f"{art.get('name', '?')}: {v}", file=sys.stderr)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    print(f"wrote {out} ({len(items)} artifacts, {len(bad)} invalid)")
    return 0

if __name__ == "__main__":
    sys.exit(main())
