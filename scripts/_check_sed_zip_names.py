"""Check if SED zip contains any SED*.txt files."""
import zipfile
from collections import Counter
from pathlib import Path

for path in sorted(Path("export").glob("SED_*.zip"))[:3]:
    with zipfile.ZipFile(path) as z:
        c = Counter()
        for n in z.namelist():
            c[n[:3]] += 1
        print(path.name, dict(c))
