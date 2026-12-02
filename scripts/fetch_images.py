"""Download freely-licensed crowd photos from Wikimedia Commons for testing.

Images are fetched through the Commons API, which also gives us the licence
and author of every file; those are written to ``credits.json`` next to the
images so the report can attribute them properly.

    python scripts/fetch_images.py --out data/online --per-query 4
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import requests

API = "https://commons.wikimedia.org/w/api.php"
UA = "crowdq-mini-project/1.0 (educational image-processing coursework)"

DEFAULT_QUERIES = [
    "crowd of people street",
    "crowded market people",
    "concert audience crowd",
    "pedestrians crossing street",
    "stadium spectators crowd",
    "railway station platform passengers",
    "protest march crowd",
    "beach crowd people",
    # transport scenes - the ones a crowd-safety demo actually cares about
    "crowded train platform commuters",
    "passengers inside train carriage",
    "crowded bus passengers",
    "bus stop queue people waiting",
    "metro subway station crowd",
    "airport terminal passengers crowd",
    "stadium crowd full seats football",
    "queue of people waiting line",
]


def _clean(html: str) -> str:
    return re.sub(r"<[^>]+>", "", html or "").strip()


def search(session: requests.Session, query: str, limit: int):
    params = {
        "action": "query", "format": "json", "generator": "search",
        "gsrsearch": f"{query} filetype:bitmap", "gsrnamespace": "6",
        "gsrlimit": str(limit * 3), "prop": "imageinfo",
        "iiprop": "url|size|extmetadata|mime", "iiurlwidth": "1280",
    }
    r = session.get(API, params=params, timeout=45)
    r.raise_for_status()
    pages = (r.json().get("query") or {}).get("pages", {})
    out = []
    for p in pages.values():
        info = (p.get("imageinfo") or [{}])[0]
        mime = info.get("mime", "")
        if mime not in ("image/jpeg", "image/png"):
            continue
        meta = info.get("extmetadata", {})
        out.append({
            "title": p.get("title", ""),
            "url": info.get("thumburl") or info.get("url"),
            "page": info.get("descriptionurl", ""),
            "license": _clean(meta.get("LicenseShortName", {}).get("value", "")),
            "artist": _clean(meta.get("Artist", {}).get("value", "")),
            "mime": mime,
            "width": info.get("thumbwidth") or info.get("width"),
            "height": info.get("thumbheight") or info.get("height"),
            "query": query,
        })
    return out[:limit]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/online")
    ap.add_argument("--per-query", type=int, default=3)
    ap.add_argument("--queries", nargs="*", default=DEFAULT_QUERIES)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": UA})

    credits, n = [], 0
    for q in args.queries:
        try:
            hits = search(session, q, args.per_query)
        except Exception as exc:
            print(f"  ! search failed for {q!r}: {exc}")
            continue
        for h in hits:
            if not h["url"]:
                continue
            raw = h["title"].replace("File:", "")
            ext = os.path.splitext(raw)[1].lower()
            if ext not in (".jpg", ".jpeg", ".png"):
                ext = ".png" if h.get("mime") == "image/png" else ".jpg"
            stem = re.sub(r"[^A-Za-z0-9]+", "_",
                          os.path.splitext(raw)[0])[:60].strip("_")
            path = os.path.join(args.out, stem + ext)
            if os.path.exists(path):
                credits.append({**h, "file": os.path.basename(path)})
                continue
            try:
                img = session.get(h["url"], timeout=60)
                img.raise_for_status()
                with open(path, "wb") as fh:
                    fh.write(img.content)
            except Exception as exc:
                print(f"  ! download failed {h['title']}: {exc}")
                continue
            credits.append({**h, "file": os.path.basename(path)})
            n += 1
            print(f"  + {os.path.basename(path)}  [{h['license']}]")

    with open(os.path.join(args.out, "credits.json"), "w", encoding="utf-8") as fh:
        json.dump(credits, fh, indent=2, ensure_ascii=False)
    print(f"\n{n} new images in {args.out} ({len(credits)} total, credits.json written)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
