"""Generate an augmented copy of the train split.

    python -m scripts.generate --llvip /data/LLVIP --ids splits/train.txt \
        --config configs/full.yaml --out out/aug_full --copies 1 --workers 8

Output:
    <out>/{visible,infrared}/train/<id>_aug<k>.jpg
    <out>/Annotations/<id>_aug<k>_rgb.xml, <id>_aug<k>_ir.xml
    <out>/manifest.jsonl   pipeline + per-sample seed and applied parameters
    <out>/stats.json       kept / dropped boxes, drop rate

Seed of frame i, copy k = seed + i * copies + k, so every file can be regenerated.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

from rgbt_aug.config import build_pipeline
from rgbt_aug.export import write_voc
from rgbt_aug.llvip import load_pair, mark_ir_only, read_ids, save_images
from rgbt_aug.manifest import Manifest

_STATE = {}


def _init(config, llvip, split, out):
    pipe, cfg = build_pipeline(config)
    _STATE.update(pipe=pipe, cfg=cfg, llvip=llvip, split=split, out=out)


def _work(job):
    i, pid, k, seed = job
    s = _STATE
    pipe = s["pipe"]
    before = dict(pipe.box_filter.stats)
    src = load_pair(s["llvip"], s["split"], pid)
    out = pipe(src, seed)
    out.pair_id = f"{pid}_aug{k}"
    if "difficult" in s["cfg"]:
        mark_ir_only(out, **s["cfg"]["difficult"])
    save_images(out, s["out"], "train")
    for m in ("rgb", "ir"):
        write_voc(out, m, s["out"] / "Annotations", f"{out.pair_id}.jpg")
    kept = pipe.box_filter.stats["kept"] - before["kept"]
    dropped = pipe.box_filter.stats["dropped"] - before["dropped"]
    return pid, out.pair_id, seed, out.history, kept, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llvip", type=Path, required=True)
    ap.add_argument("--split", default="train", help="official LLVIP folder the ids live in")
    ap.add_argument("--ids", type=Path, default=Path("splits/train.txt"))
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--copies", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="only the first N ids (for a quick check)")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    ids = read_ids(args.ids)
    if args.limit:
        ids = ids[:args.limit]
    jobs = [(i, pid, k, args.seed + i * args.copies + k)
            for i, pid in enumerate(ids) for k in range(args.copies)]

    pipe, _ = build_pipeline(args.config)
    manifest = Manifest(args.out / "manifest.jsonl", pipe.describe(), str(args.config))
    kept = dropped = 0
    init_args = (args.config, args.llvip, args.split, args.out)
    if args.workers > 1:
        with Pool(args.workers, initializer=_init, initargs=init_args) as pool:
            results = pool.imap(_work, jobs, chunksize=16)
            for n, (pid, out_id, seed, hist, kk, dd) in enumerate(results, 1):
                manifest.add(pid, out_id, seed, hist)
                kept, dropped = kept + kk, dropped + dd
                if n % 500 == 0:
                    print(f"{n}/{len(jobs)}")
    else:
        _init(*init_args)
        for n, job in enumerate(jobs, 1):
            pid, out_id, seed, hist, kk, dd = _work(job)
            manifest.add(pid, out_id, seed, hist)
            kept, dropped = kept + kk, dropped + dd
            if n % 500 == 0:
                print(f"{n}/{len(jobs)}")

    total = kept + dropped
    stats = {"samples": len(jobs), "boxes_kept": kept, "boxes_dropped": dropped,
             "drop_rate": dropped / total if total else 0.0}
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(stats)


if __name__ == "__main__":
    main()
