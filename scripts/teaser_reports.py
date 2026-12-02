"""CheXOne findings for the original and the counterfactual of gallery candidates (scripts/figure_gallery.py), for the teaser.
Same generator and parsing as scripts/vlm_reports.py (CheXOne instruct prompt, 512 px, greedy; RadGraph-XL + SapBERT linking).
Counterfactual = the delivered residual output at the candidate's ranking setting. CheXpert images only (local weights).
Writes <out>.json: per candidate id the two reports, the parsed findings and whether the target changed as intended.
  python scripts/teaser_reports.py <candidates.json> <out.json> [--ids EFF-add-1 ...]   (radgraph environment)
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cf_protocol  # noqa: E402
from cf_protocol import load_setting  # noqa: E402
from mine_concept_graph import Linker  # noqa: E402
from vlm_reports import Reporter, parse, reported  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("candidates")
parser.add_argument("out")
parser.add_argument("--ids", nargs="*")
args = parser.parse_args()
cf_protocol._dataset["name"] = "chexpert"
cands = json.loads(Path(args.candidates).read_text())
ids = args.ids or list(cands)
orig, edit = [], []
for cid in ids:
    c = cands[cid]
    rec = load_setting(Path(c["run"]), c["target"], c["ranking setting"].replace(" (residual)", ""))
    j = rec["rows"].index(c["row"])
    o = rec["original"][j : j + 1].to(torch.int16)
    e = (o + rec["edited"][j : j + 1].to(torch.int16) - rec["reference"][j : j + 1].to(torch.int16)).clamp(0, 255).to(torch.uint8)
    orig.append(o.to(torch.uint8))
    edit.append(e)
from radgraph import RadGraph  # noqa: E402

reporter = Reporter(8)
radgraph, linker = RadGraph(model_type="radgraph-xl", cuda=0), Linker("cuda")
r_orig, r_edit = reporter(torch.cat(orig)), reporter(torch.cat(edit))
p_orig, p_edit = parse(r_orig, radgraph, linker), parse(r_edit, radgraph, linker)
out = {}
for cid, ro, re_, po, pe in zip(ids, r_orig, r_edit, p_orig, p_edit):
    t, d = cands[cid]["target"], cands[cid]["direction"]
    before, after = reported(po["findings"], t), reported(pe["findings"], t)
    success = (not before and after) if d == "add" else (before and not after)
    others = sorted(n for n in set(po["findings"]) | set(pe["findings"]) if n != t and reported(po["findings"], n) != reported(pe["findings"], n))
    out[cid] = {"target": t, "direction": d, "success": success, "other findings changed": others, "original report": ro, "counterfactual report": re_,
                "original parsed": po, "counterfactual parsed": pe}
    print(f"{cid}: success {success}, others changed {others}", flush=True)
Path(args.out).write_text(json.dumps(out, indent=1))
print("wrote", args.out)
