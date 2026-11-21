"""Transcribe Tables 5, 6 and 7 of the article from its JATS XML (sources/10.3390--s26165286.xml,
the Europe PMC full text) into table5.csv, table6.csv and table7.csv.

Every cell of the form "0.831±0.009" is split into a mean column and an SD column. The
variant / method names are cleaned of the line breaks that the XML keeps inside cells.

Run:  python transcribe_tables.py
"""

import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
XML = HERE / "sources" / "10.3390--s26165286.xml"


def cells(xml, caption_start):
    i = xml.find(caption_start)
    j = xml.rfind("<table-wrap", 0, i)
    k = xml.find("</table-wrap>", i)
    block = xml[j:k]
    rows = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", block, flags=re.S):
        row = []
        for td in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, flags=re.S):
            txt = re.sub(r"<[^>]+>", "", re.sub(r"<break\s*/>", " ", td))
            row.append(re.sub(r"\s+", " ", txt).strip())
        rows.append(row)
    return rows


def main():
    if not XML.exists():
        sys.exit(f"missing {XML}: save the Europe PMC article XML there first")
    xml = XML.read_text(encoding="utf-8")
    for n, cap in ((5, "Performance comparison of different methods on cognitive bias recognition"),
                   (6, "Performance comparison of different methods on psychological risk"),
                   (7, "Ablation study of different components in MLBS-Net")):
        rows = cells(xml, cap)
        head, body = rows[0], rows[1:]
        out = [[head[0]]]
        for h in head[1:]:
            out[0] += [f"{h} mean", f"{h} SD"]
        for r in body:
            line = [r[0]]
            for c in r[1:]:
                m = re.fullmatch(r"\s*([0-9.]+)\s*±\s*([0-9.]+)\s*", c)
                line += [m.group(1), m.group(2)] if m else [c, ""]
            out.append(line)
        path = HERE / f"table{n}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(out)
        print(f"wrote {path.name}: {len(body)} rows, columns {head}")


if __name__ == "__main__":
    main()
