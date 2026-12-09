"""Fail if any tracked file is binary or larger than a size limit: the repository holds source, configs, and docs only."""
import subprocess
import sys

LIMIT = 1_000_000  # bytes

bad = []
for path in subprocess.run(["git", "ls-files"], check=True, capture_output=True, text=True).stdout.split():
    with open(path, "rb") as f:
        data = f.read()
    if len(data) > LIMIT:
        bad.append(f"{path}: {len(data)} bytes (limit {LIMIT})")
    elif b"\0" in data[:8192]:
        bad.append(f"{path}: binary")
for b in bad:
    print(b)
sys.exit(1 if bad else 0)
