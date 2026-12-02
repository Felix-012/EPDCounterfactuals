"""Merge the saved counterfactuals of part runs into one run directory (scripts/cf_protocol.save format): per target, only
rows complete in every setting of a directory are taken (a row interrupted mid-way is dropped), rows must not repeat across
directories, and each setting file is rewritten in ascending row order. The destination may already hold rows (it is a source too).
  python scripts/merge_runs.py <dest run> <part run> [<part run> ...]
"""

import sys
from collections import defaultdict
from pathlib import Path

import torch

dest, parts = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
sources = [dest] + parts
files = defaultdict(dict)  # name -> {source: record}
for src in sources:
    for f in sorted((src / "images").glob("*.pt")):
        files[f.name][src] = torch.load(f, weights_only=False)
targets = {name.split("__")[0] for name in files}
complete = {}  # (source, target) -> rows complete in every setting of that target
for src in sources:
    for t in targets:
        sets = [set(recs[src]["rows"]) for name, recs in files.items() if name.split("__")[0] == t and src in recs]
        n_settings = sum(1 for name in files if name.split("__")[0] == t)
        complete[(src, t)] = set.intersection(*sets) if sets and len(sets) == n_settings else set()
for name, recs in files.items():
    t = name.split("__")[0]
    first = next(iter(recs.values()))
    rows, parts_out = [], {k: [] for k in ("original", "reference", "edited")}
    for src, rec in recs.items():
        idx = [i for i, r in enumerate(rec["rows"]) if r in complete[(src, t)]]
        overlap = set(rec["rows"][i] for i in idx) & set(rows)
        if overlap:
            raise SystemExit(f"{name}: rows {sorted(overlap)} in more than one directory")
        rows += [rec["rows"][i] for i in idx]
        for k in parts_out:
            parts_out[k].append(rec[k][idx])
    order = sorted(range(len(rows)), key=lambda i: rows[i])
    merged = {k: torch.cat(v)[order] for k, v in parts_out.items()}
    out = {k: v for k, v in first.items() if k not in ("rows", "original", "reference", "edited")} | {"rows": [rows[i] for i in order], **merged}
    (dest / "images").mkdir(parents=True, exist_ok=True)
    torch.save(out, dest / "images" / f"{name}.tmp")
    (dest / "images" / f"{name}.tmp").replace(dest / "images" / name)
    print(f"{name}: {len(rows)} rows", flush=True)
