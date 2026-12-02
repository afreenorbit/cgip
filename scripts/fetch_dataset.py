"""Download a real, annotated crowd-counting set (images + head points).

Source: the public Hugging Face dataset `Bach8/crowd-counting-mixed-dataset`
(`data/mixed/pool_900`), a 900-image pool mixed from four standard crowd
benchmarks:

    ShanghaiTech part B  - street scenes (the plan's main dataset)
    Mall                 - indoor shopping mall CCTV (the plan's dataset)
    FDST                 - fixed-camera surveillance scenes
    Beijing-BRT          - bus rapid-transit station platforms

Each image has a .npy of (x, y, head_size) head annotations, so both the
frame count and the per-region count are exact ground truth.

    python scripts/fetch_dataset.py --out data/real --limit 600

The files land in their own directory and are only ever read as data.
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import requests

REPO = "Bach8/crowd-counting-mixed-dataset"
RAW = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
POOL = "data/mixed/pool_900/"
UA = "crowdq-mini-project/1.0 (educational image-processing coursework)"


def get_manifest(session: requests.Session, name: str):
    r = session.get(RAW + POOL + name, timeout=90)
    r.raise_for_status()
    text = r.content.decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


def fetch(session: requests.Session, rel: str, dest: str) -> bool:
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return False
    r = session.get(RAW + rel, timeout=120)
    r.raise_for_status()
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "wb") as fh:
        fh.write(r.content)
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/real")
    ap.add_argument("--limit", type=int, default=600,
                    help="max images per split (train/val)")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    session = requests.Session()
    session.headers.update({"User-Agent": UA})
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for split, man in (("train", "train_manifest.csv"), ("val", "val_manifest.csv")):
        try:
            got = get_manifest(session, man)
        except Exception as exc:
            print(f"! cannot read {man}: {exc}")
            return 2
        got = got[:args.limit]
        for r in got:
            r["split"] = split
        rows += got
        print(f"{split}: {len(got)} images listed")

    index = []
    jobs = []
    for r in rows:
        img_rel, npy_rel = r["output_image"], r["output_npy"]
        img_dest = os.path.join(args.out, "images", os.path.basename(img_rel))
        npy_dest = os.path.join(args.out, "points", os.path.basename(npy_rel))
        jobs.append((img_rel, img_dest))
        jobs.append((npy_rel, npy_dest))
        index.append({
            "image": os.path.basename(img_rel),
            "points": os.path.basename(npy_rel),
            "count": int(float(r["count"])),
            "source": r["source"],
            "scene": r.get("scene", ""),
            "split": r["split"],
        })

    done = {"n": 0, "new": 0, "err": 0}

    def work(job):
        rel, dest = job
        try:
            if fetch(session, rel, dest):
                done["new"] += 1
        except Exception:
            done["err"] += 1
        done["n"] += 1
        if done["n"] % 200 == 0:
            print(f"  {done['n']}/{len(jobs)} files", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, jobs))

    import json
    index = [r for r in index
             if os.path.exists(os.path.join(args.out, "images", r["image"]))
             and os.path.exists(os.path.join(args.out, "points", r["points"]))]
    with open(os.path.join(args.out, "index.json"), "w", encoding="utf-8") as fh:
        json.dump({"source_repo": REPO, "pool": POOL, "items": index}, fh, indent=2)

    by_src = {}
    for r in index:
        by_src[r["source"]] = by_src.get(r["source"], 0) + 1
    print(f"\n{len(index)} usable images in {args.out} "
          f"({done['new']} downloaded, {done['err']} failed)")
    for k, v in sorted(by_src.items()):
        print(f"  {k:<18} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
