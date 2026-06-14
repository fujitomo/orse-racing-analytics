"""Check SED zip contents across years."""
import zipfile
from pathlib import Path

for path in sorted(Path("export").glob("SED_*.zip")):
    with zipfile.ZipFile(path) as z:
        sample = z.namelist()[0]
        ext = Path(sample).suffix
        prefix = sample[:3]
        data = z.read(sample)
        mod374 = len(data) % 374
        print(f"{path.name}: {len(z.namelist())} files, sample={sample}, size={len(data)}, mod374={mod374}")
