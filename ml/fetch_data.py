"""Download the openly licensed training images into data/ (git-ignored).

    uv run --project edge python ml/fetch_data.py

Sources (every image keeps its licence and author in data/manifest.csv):
- akirsch1/waste-bin-dataset on Hugging Face (CC BY-SA 4.0): real and
  simulated waste bins labelled empty / half-full / full.
- Wikimedia Commons search results (CC BY, CC BY-SA, CC0 or public domain only)
  for sinks, gloves, cutting boards and head coverings. Search results are only candidates:
  the labels used for training are checked by hand in ml/labels/*.csv.
"""

from __future__ import annotations

import csv
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
AGENT = "CleanScanResearch/0.1 (https://github.com/aliyarovasm/cleanscan)"
OPEN_LICENCES = re.compile(r"^(cc0|cc by(-sa)? [\d.]+|public domain|pd)", re.I)

BIN_DATASET = "akirsch1/waste-bin-dataset"
SIMULATED_PER_CLASS = 120

# Commons search queries per topic; results are reviewed by hand before training.
COMMONS_QUERIES = {
    "sink": [
        "dirty dishes in sink",
        "sink full of dishes",
        "dishes kitchen sink",
        "empty kitchen sink",
        "stainless steel kitchen sink",
        "kitchen sink faucet",
        "washing up",
        "unwashed dishes",
        "dirty plates kitchen",
        "pile of dishes",
        "dishes waiting to be washed",
    ],
    "gloves": [
        "disposable gloves food",
        "nitrile gloves hands",
        "food handler gloves",
        "chef cutting vegetables hands",
        "kneading dough hands",
        "hands preparing food",
    ],
    "board": [
        "colour coded chopping boards",
        "colored cutting boards",
        "plastic cutting board",
        "chopping board meat",
        "cutting raw meat",
        "raw chicken cutting board",
        "fish on cutting board",
        "vegetables on cutting board",
        "chopping vegetables",
        "bread on cutting board",
        "cheese board cutting",
    ],
    "head": [
        "hairnet",
        "food worker hairnet",
        "chef hat kitchen",
        "cook kitchen restaurant",
        "baker bakery working",
    ],
}
COMMONS_PER_QUERY = 60


def get(url: str, timeout: float = 30) -> bytes:
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers={"User-Agent": AGENT}), timeout=timeout) as resp:
                return resp.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def fetch_bins() -> list[dict]:
    info = json.loads(get(f"https://huggingface.co/api/datasets/{BIN_DATASET}"))
    files = [
        s["rfilename"] for s in info["siblings"] if s["rfilename"].endswith(".png") and "/" in s["rfilename"]
    ]
    rng = random.Random(0)
    chosen = [f for f in files if f.startswith("real/")]
    for label in ("empty", "halffull", "full"):
        sim = sorted(f for f in files if f.startswith(f"simulated/{label}/"))
        chosen += rng.sample(sim, min(SIMULATED_PER_CLASS, len(sim)))
    rows = []
    for f in chosen:
        split, label, name = f.split("/")
        rows.append(
            {
                "path": f"bins/{split}_{label}_{name}",
                "topic": "bin",
                "label": "full" if label == "full" else "not_full",
                "detail": f"{split}/{label}",
                "url": f"https://huggingface.co/datasets/{BIN_DATASET}/resolve/main/{f}",
                "licence": "CC BY-SA 4.0",
                "author": "André Kirsch, Jan Rexilius",
            }
        )
    return rows


def commons_search(query: str, limit: int) -> list[dict]:
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrnamespace": 6,
        "gsrsearch": f"{query} filetype:bitmap",
        "gsrlimit": limit,
        "prop": "imageinfo",
        "iiprop": "url|extmetadata",
        "iiurlwidth": 448,
    }
    data = json.loads(get("https://commons.wikimedia.org/w/api.php?" + urlencode(params)))
    rows = []
    for page in sorted(data.get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 0)):
        ii = (page.get("imageinfo") or [{}])[0]
        meta = ii.get("extmetadata", {})
        licence = meta.get("LicenseShortName", {}).get("value", "")
        if not OPEN_LICENCES.match(licence) or "thumburl" not in ii:
            continue
        author = re.sub(r"<[^>]+>", "", meta.get("Artist", {}).get("value", "")).strip()[:80]
        rows.append(
            {
                "url": ii["thumburl"],
                "page": "https://commons.wikimedia.org/wiki/" + quote(page["title"].replace(" ", "_")),
                "licence": licence,
                "author": author or "unknown",
            }
        )
    return rows


def fetch_commons() -> list[dict]:
    rows, seen = [], set()
    for topic, queries in COMMONS_QUERIES.items():
        for query in queries:
            for r in commons_search(query, COMMONS_PER_QUERY):
                if r["page"] in seen:
                    continue
                seen.add(r["page"])
                stem = re.sub(r"[^A-Za-z0-9]+", "_", r["page"].rsplit(":", 1)[-1])[:80]
                ext = ".png" if r["url"].lower().endswith(".png") else ".jpg"
                rows.append(
                    {"path": f"commons/{topic}/{stem}{ext}", "topic": topic, "label": "", "detail": query} | r
                )
            time.sleep(0.5)  # be polite to the Commons API
    return rows


def download(row: dict) -> bool:
    out = DATA / row["path"]
    if out.exists():
        return True
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(get(row["url"]))
        return True
    except OSError as e:
        print(f"  skip {row['url']}: {e}", file=sys.stderr)
        return False


def main() -> None:
    rows = fetch_bins() + fetch_commons()
    print(f"Downloading {len(rows)} images into {DATA} ...")
    with ThreadPoolExecutor(6) as pool:
        ok = list(pool.map(download, rows))
    rows = [r for r, good in zip(rows, ok, strict=True) if good]
    fields = ["path", "topic", "label", "detail", "url", "page", "licence", "author"]
    with (DATA / "manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Done: {len(rows)} images, manifest in {DATA / 'manifest.csv'}")


if __name__ == "__main__":
    main()
