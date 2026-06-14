"""Find SED txt sources on disk."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

roots = [
    Path(r"c:\Users\fujit\Desktop"),
    Path("export"),
]

by_parent: dict[str, int] = defaultdict(int)
samples: dict[str, str] = {}

for root in roots:
    if not root.exists():
        continue
    for p in root.rglob("SED*.txt"):
        if p.stat().st_size < 1000:
            continue
        key = str(p.parent)
        by_parent[key] += 1
        samples.setdefault(key, p.name)

print("=== SED txt sources ===")
for k, v in sorted(by_parent.items(), key=lambda x: -x[1]):
    print(f"{v:4d}  {k}  (e.g. {samples[k]})")
