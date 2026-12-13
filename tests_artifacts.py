"""Self-check for artifacts.py + report.py. Run: python tests_artifacts.py"""
import os, tempfile
from pathlib import Path

tmp = Path(tempfile.mkdtemp(prefix="brainlab-artifacts-"))
os.environ["BRAINLAB_ARTIFACTS"] = str(tmp / "artifacts")

import artifacts, report

good = artifacts.record("noise-floor", {"seed": 0}, {"kl": 0.123456, "n": 8}, {"identity": 0.5}, "valid one")
bad = artifacts.record("ablate-layer16", {"layer": 16}, {}, None, "invalid one")

items = artifacts.load_all()
assert len(items) == 2, items
by_name = {a["name"]: a for a in items}
assert artifacts.validate(by_name["noise-floor"]) == [], artifacts.validate(by_name["noise-floor"])
bad_v = artifacts.validate(by_name["ablate-layer16"])
assert any("results is empty" in v for v in bad_v), bad_v
assert any("requires controls" in v for v in bad_v), bad_v

out = tmp / "REPORT.md"
assert report.main(["--out", str(out)]) == 0
doc = out.read_text(encoding="utf-8")
assert "## noise-floor" in doc, doc
assert "## INVALID" in doc and "ablate-layer16" in doc.split("## INVALID", 1)[1], doc
assert "0.1235" in doc, doc

empty = tmp / "empty"
os.environ["BRAINLAB_ARTIFACTS"] = str(empty)
assert report.main(["--out", str(tmp / "EMPTY.md")]) == 0
assert "No artifacts found." in (tmp / "EMPTY.md").read_text(encoding="utf-8")

print(f"wrote {good.name}, {bad.name}")
print(f"invalid violations: {bad_v}")
print(doc)
print("OK")
