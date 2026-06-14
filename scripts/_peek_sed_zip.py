"""Temporary: peek SED zip file structure."""
import zipfile

with zipfile.ZipFile("export/SED_2024.zip") as z:
    name = z.namelist()[0]
    data = z.read(name)

print("file:", name)
print("size:", len(data))
print("first 20 bytes:", data[:20])
print("record length guess 374:", len(data) % 374, "remainder for 374")
print("record count 374:", len(data) // 374)
# check for newlines
print("newline count:", data.count(b"\n"), data.count(b"\r\n"))
