"""Check SKB zip - might be SED equivalent."""
import zipfile
from pathlib import Path

for kind in ["SKB", "UKC", "BAC"]:
    path = Path(f"export/{kind}_2024.zip")
    if not path.exists():
        continue
    with zipfile.ZipFile(path) as z:
        sample = z.namelist()[0]
        data = z.read(sample)
        print(f"=== {kind} === sample={sample} size={len(data)} mod374={len(data)%374} head={data[:40]!r}")
