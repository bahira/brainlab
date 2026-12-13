"""A small, offline, repo-local text corpus for calibration and controls.

The CI runner is Linux and has none of the laptop's Temp clones, so the corpus
must come from the repository itself. Markdown prose plus code lines give
diverse anchor text without any download.
"""
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def lines(n, min_len=40, max_len=200):
    out = []
    for f in sorted(list(ROOT.rglob("*.md")) + list(ROOT.rglob("*.py"))):
        if ".git" in f.parts:
            continue
        try:
            text = f.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for l in text.splitlines():
            l = l.strip()
            if min_len <= len(l) <= max_len and not l.startswith(("#", "|", "```", "[", ">", "-")):
                out.append(l)
    random.seed(0)
    random.shuffle(out)
    return out[:n]


if __name__ == "__main__":
    for n in (100, 500, 1000, 2000):
        print(f"n={n}: {len(lines(n))} lines available")
