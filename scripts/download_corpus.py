"""Download the papers in data/papers.csv, checking each arXiv id against its real title.

Version 1 of this project had 5 wrong arXiv ids out of 15, so 5 of its papers were never in the
index. This script asks arXiv for the real title of every id first, and stops if any title does
not match the one in the CSV.
"""

import csv
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx

CSV = Path("data/papers.csv")
OUT = Path("data/corpus")
# arXiv's API replies in the Atom XML format; this prefix is needed to find its elements.
ATOM = {"a": "http://www.w3.org/2005/Atom"}


def arxiv_titles(ids: list[str]) -> dict[str, str]:
    """Ask arXiv for the titles of all ids in one request."""
    response = httpx.get(
        "https://export.arxiv.org/api/query",
        params={"id_list": ",".join(ids), "max_results": len(ids)},
        timeout=60,
    )
    response.raise_for_status()
    titles = {}
    for entry in ET.fromstring(response.text).findall("a:entry", ATOM):
        # The entry id is a URL such as http://arxiv.org/abs/1809.00219v2; keep "1809.00219".
        arxiv_id = re.search(r"abs/([\d.]+?)(?:v\d+)?$", entry.findtext("a:id", "", ATOM)).group(1)
        # Titles come wrapped over several lines; join them into one.
        titles[arxiv_id] = " ".join(entry.findtext("a:title", "", ATOM).split())
    return titles


def main() -> None:
    with CSV.open(encoding="utf-8", newline="") as f:
        papers = list(csv.DictReader(f))

    # --- 1. Check every id before downloading anything ---
    actual = arxiv_titles([p["arxiv_id"] for p in papers])
    wrong = [p for p in papers if actual.get(p["arxiv_id"], "").lower() != p["title"].lower()]
    for p in wrong:
        print(f"{p['arxiv_id']}: expected {p['title']!r}, arXiv has {actual.get(p['arxiv_id'])!r}")
    if wrong:
        sys.exit("Fix data/papers.csv before downloading.")

    # --- 2. Download the PDFs that are not already here ---
    OUT.mkdir(parents=True, exist_ok=True)
    for p in papers:
        target = OUT / f"{p['arxiv_id']}.pdf"
        if target.exists():
            continue
        print(f"downloading {p['name']}")
        response = httpx.get(
            f"https://arxiv.org/pdf/{p['arxiv_id']}", follow_redirects=True, timeout=120
        )
        response.raise_for_status()
        target.write_bytes(response.content)
        time.sleep(3)  # arXiv asks for at most one request every three seconds
    print(f"{len(papers)} papers ready in {OUT}")


if __name__ == "__main__":
    main()
