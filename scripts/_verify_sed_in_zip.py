"""Verify SED txt inside zip is proper fixed-length format."""
import zipfile

with zipfile.ZipFile("export/SED_2010.zip") as z:
    sed_files = [n for n in z.namelist() if n.startswith("SED") and n.endswith(".txt")]
    print("SED files:", len(sed_files), "sample:", sed_files[0])
    data = z.read(sed_files[0])
    print("size:", len(data), "mod374:", len(data) % 374, "records:", len(data) // 374)
