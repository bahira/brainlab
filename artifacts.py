"""Machine-readable experiment artifacts: write, load, validate."""
import json, os, re, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1
CONTROL_PREFIXES = ("ablate", "plato")
REQUIRED = ("schema_version", "name", "timestamp", "git_head", "config", "results", "controls", "notes")

def root():
    return Path(os.environ.get("BRAINLAB_ARTIFACTS", Path(__file__).resolve().parent / "artifacts"))

def git_head():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return ""

def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "artifact"

def record(name, config, results, controls=None, notes=""):
    now = datetime.now(timezone.utc)
    a = {
        "schema_version": SCHEMA_VERSION,
        "name": name,
        "timestamp": now.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "git_head": git_head(),
        "config": config,
        "results": results,
        "controls": controls,
        "notes": notes,
    }
    path = root() / f"{slug(name)}-{now.strftime('%Y%m%dT%H%M%S%fZ')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(a, indent=2), encoding="utf-8")
    return path

def load_all():
    out = []
    for p in root().glob("*.json"):
        try:
            a = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            print(f"warning: skipping unreadable artifact {p}: {e}", file=sys.stderr)
            continue
        if isinstance(a, dict):
            out.append(a)
    return sorted(out, key=lambda a: str(a.get("timestamp", "")))

def validate(a):
    v = []
    for k in REQUIRED:
        if k not in a:
            v.append(f"missing key: {k}")
    if a.get("schema_version") != SCHEMA_VERSION:
        v.append(f"schema_version must be {SCHEMA_VERSION}")
    for k in ("name", "timestamp", "git_head", "notes"):
        if k in a and not isinstance(a[k], str):
            v.append(f"{k} must be a string")
    for k in ("config", "results"):
        if k in a and not isinstance(a[k], dict):
            v.append(f"{k} must be an object")
    if "controls" in a and a["controls"] is not None and not isinstance(a["controls"], dict):
        v.append("controls must be an object or null")
    if isinstance(a.get("results"), dict) and not a["results"]:
        v.append("results is empty")
    name = a.get("name")
    if isinstance(name, str) and name.lower().startswith(CONTROL_PREFIXES) and not a.get("controls"):
        v.append(f"artifact '{name}' requires controls")
    return v
