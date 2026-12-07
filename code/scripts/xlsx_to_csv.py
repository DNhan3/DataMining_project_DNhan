"""Convert Online Retail.xlsx to CSV using only the standard library (no openpyxl/pandas)."""
import csv, re, sys, zipfile
from datetime import datetime, timedelta
from xml.etree import ElementTree as ET

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

def col_index(ref):
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group():
        n = n * 26 + ord(ch) - 64
    return n - 1

def convert(src, dst):
    with zipfile.ZipFile(src) as z:
        shared = []
        with z.open("xl/sharedStrings.xml") as f:
            for _, el in ET.iterparse(f):
                if el.tag == NS + "si":
                    shared.append("".join(t.text or "" for t in el.iter(NS + "t")))
                    el.clear()
        sheet = [n for n in z.namelist() if n.startswith("xl/worksheets/sheet")][0]
        rows = 0
        with z.open(sheet) as f, open(dst, "w", newline="", encoding="utf-8") as out:
            w = csv.writer(out)
            for _, el in ET.iterparse(f):
                if el.tag != NS + "row":
                    continue
                cells = {}
                for c in el.findall(NS + "c"):
                    v = c.find(NS + "v")
                    if v is None or v.text is None:
                        inl = c.find(NS + "is")
                        val = "".join(t.text or "" for t in inl.iter(NS + "t")) if inl is not None else ""
                    elif c.get("t") == "s":
                        val = shared[int(v.text)]
                    else:
                        val = v.text
                    cells[col_index(c.get("r"))] = (val, c.get("t"))
                row = []
                for i in range(8):
                    val, t = cells.get(i, ("", None))
                    if i == 4 and rows > 0 and val and t != "s":      # InvoiceDate: Excel serial
                        val = (datetime(1899, 12, 30) + timedelta(days=float(val))).replace(microsecond=0).strftime("%Y-%m-%d %H:%M:%S")
                    elif i == 6 and val and t != "s":                 # CustomerID: 17850.0 -> 17850
                        val = str(int(float(val)))
                    row.append(val)
                w.writerow(row)
                rows += 1
                el.clear()
    print(f"{rows - 1} data rows written to {dst}")

if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
