"""Inspect JRDB zip file formats."""
import zipfile
from pathlib import Path

for kind in ["SED", "TYB", "HJC", "KAB"]:
    path = Path(f"export/{kind}_2024.zip")
    if not path.exists():
        continue
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        sample = names[0]
        data = z.read(sample)
        print(f"=== {kind}_2024 ===")
        print(f"  files: {len(names)}")
        print(f"  sample: {sample}")
        print(f"  size: {len(data)} bytes")
        print(f"  head: {data[:50]!r}")
        if kind == "SED":
            print(f"  mod374: {len(data) % 374}")
