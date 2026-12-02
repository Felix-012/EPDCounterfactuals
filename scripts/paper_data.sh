#!/bin/bash
# Collect everything the paper's figures and tables need into one directory of small JSON files (metrics only, no images):
#   bash scripts/paper_data.sh <out dir>     (on a workstation, from the code mirror; then copy <out dir> to paper_assets/data)
# Main tables: matched values on the rows every displayed method shares (scripts/pareto_figure.py --intersect), XRV and
# RAD-DINO effect axes, levels 0.25 / 0.5 / 0.8 of the real gap. Ablations: the Pareto summaries written when they ran
# (200-step TTO, each judged on its own; compared only within an ablation on the same strength grid).
set -eu
OUT=$1; mkdir -p $OUT
R=${CFX_RUNS:?set CFX_RUNS to an absolute directory outside the repository}; PY=${CFX_PY:-python}; G=$R/figures/raddino_gap.json
export CUDA_VISIBLE_DEVICES=""
# our runs: VARIANT=frozen (default; scripts/final_runs.sh, related_runs.sh, the s16 runs) or VARIANT=e4 (scripts/final_eot4.sh: the setting
# selected by the validation sweep, 2026-11-27; same rows, strengths and baselines)
VARIANT=${VARIANT:-frozen}
SL=(pleural_effusion edema cardiomegaly atelectasis consolidation pneumothorax)
if [ $VARIANT = e4 ]; then
  ADD="TTO=$R/res-e4-add-p19-a TTO=$R/res-e4-add-p19-b"; RM="TTO=$R/res-e4-rm-p19-a TTO=$R/res-e4-rm-p19-b"  # s 1 2 4 8 16 in one run
  FULL=""; for t in "${SL[@]}"; do FULL="$FULL TTO=$R/res-e4-full-$t"; done
  CX="TTO=$R/res-e4-cx-0 TTO=$R/res-e4-cx-1 TTO=$R/res-e4-cx-2"; REFIT="Refit=$R/res-e4-cxrefit-0 Refit=$R/res-e4-cxrefit-1 Refit=$R/res-e4-cxrefit-2"
  EST_ADD=""; EST_RM=""
  for e in procrustes projection; do L=$([ $e = procrustes ] && echo PROC || echo PROJ); for h in a b; do
    EST_ADD="$EST_ADD $L=$R/res-e4-est-$e-add-p19-$h"; EST_RM="$EST_RM $L=$R/res-e4-est-$e-rm-p19-$h"; done; done
  EF=$R/eval-final-e4; export CHEXONE=vlm-reports/final_e4_prism_all_settings.json OURS_RUNS="res-e4-add-p19-a res-e4-add-p19-b" REV_RUNS="e4-rev-p19-a e4-rev-p19-b"
elif [ $VARIANT = frozen ]; then
  ADD="TTO=$R/res-tto-steps50-lr003-p19-a TTO=$R/res-tto-steps50-lr003-p19-b TTO=$R/res-tto50-s16-p19-a TTO=$R/res-tto50-s16-p19-b"  # s 1 2 4 8 + 16 (added 2026-11-26)
  RM="TTO=$R/res-rm-tto50-p19-a TTO=$R/res-rm-tto50-p19-b TTO=$R/res-rm-tto50-s16-p19-a TTO=$R/res-rm-tto50-s16-p19-b"
  FULL="TTO=$R/res-full-tto50-0 TTO=$R/res-full-tto50-1 TTO=$R/res-full-tto50-2"
  CX="TTO=$R/res-cx-tto50-a TTO=$R/res-cx-tto50-b"; REFIT="Refit=$R/res-cx-tto50-refit-a Refit=$R/res-cx-tto50-refit-b"
  EST_ADD="PROC=$R/res-est50-procrustes-add-p19-a PROC=$R/res-est50-procrustes-add-p19-b PROJ=$R/res-est50-projection-add-p19-a PROJ=$R/res-est50-projection-add-p19-b"
  EST_RM="PROC=$R/res-est50-procrustes-rm-p19-a PROC=$R/res-est50-procrustes-rm-p19-b PROJ=$R/res-est50-projection-rm-p19-a PROJ=$R/res-est50-projection-rm-p19-b"
  EF=$R/eval-final; export CHEXONE=vlm-reports/final_all_settings.json OURS_RUNS="res-tto-steps50-lr003-p19-a res-tto-steps50-lr003-p19-b" REV_RUNS="rev-tto50-p19-a rev-tto50-p19-b"
else echo "VARIANT: frozen | e4"; exit 2; fi
echo "variant: $VARIANT" > $OUT/VARIANT
METRICS=("|leak| RAD-DINO" "|leak| MedSigLIP" "xrv related |shift|" "xrv unrelated |shift|" "lpips-alex to original" "atypicality" "patient retrieval" "localisation")
table() {  # name axis gapfile runs... -- methods...
  local name=$1 axis=$2 gap=$3; shift 3
  $PY scripts/pareto_figure.py "$@" --intersect --metrics "${METRICS[@]}" --axis $axis --raddino_gap $gap --levels $(seq -s " " 0.05 0.05 2.0) \
    --out $OUT/tmpfig_${name}_$axis > $OUT/table_${name}_$axis.log 2>&1
  mv $OUT/tmpfig_${name}_$axis.json $OUT/table_${name}_$axis.json; rm -f $OUT/tmpfig_${name}_$axis.png $OUT/tmpfig_${name}_$axis.pdf
}
M_BASE=("RadEdit|RadEdit (masked)=RadEdit (masked)" "Diffusion|SDEdit (residual)=SDEdit" "Diffusion|DDIM inversion (residual)=DDIM inversion"
        "LS-xrv|latent shift=Latent Shift" "LS-xrv|AE ridge + cov.=AE ridge + cov." "PRISM|PRISM (residual)=PRISM")
PR_ADD=""; PR_RM=""; PR_CX=""  # PRISM (scripts/prism_runs.sh): one run directory per finding
for t in pleural_effusion edema cardiomegaly atelectasis consolidation pneumothorax; do
  PR_ADD="$PR_ADD PRISM=$R/prism-p19-add-$t"; PR_RM="$PR_RM PRISM=$R/prism-p19-rm-$t"; PR_CX="$PR_CX PRISM=$R/prism-chexpert-add-$t"; done
for axis in xrv raddino; do
  table p19_add $axis $G $ADD RadEdit=$R/baselines-radedit-p19 Diffusion=$R/res-baselines-diffusion-p19-v2 LS-xrv=$R/baselines-latent-p19 $PR_ADD \
    --methods "TTO|TTO optimised (residual)=Ours" "${M_BASE[@]}"
  table p19_remove $axis $G $RM RadEdit=$R/rm-radedit-p19 Diffusion=$R/res-rm-diffusion-p19 LS-xrv=$R/rm-latent-p19 $PR_RM \
    --methods "TTO|TTO optimised (residual)=Ours" "${M_BASE[@]}"
  table full $axis $G $FULL Diffusion=$R/res-full-diffusion LS-xrv=$R/full-latent \
    --methods "TTO|TTO optimised (residual)=Ours" "Diffusion|SDEdit (residual)=SDEdit" "Diffusion|DDIM inversion (residual)=DDIM inversion" \
              "LS-xrv|latent shift=Latent Shift" "LS-xrv|AE ridge + cov.=AE ridge + cov."
  table chexpert $axis $R/figures/raddino_gap_chexpert.json $CX $REFIT \
    RadEdit=$R/cx-radedit Diffusion=$R/res-cx-diffusion LS-xrv=$R/cx-latent $PR_CX \
    --methods "TTO|TTO optimised (residual)=Ours" "Refit|TTO optimised (residual)=Ours (CheXpert refit)" "${M_BASE[@]}"
done
# CheXpert removal (scripts/chexpert_removal.sh; eot4 runs only): every positive validation image, at most 64 per finding
rm -f $OUT/table_chexpert_remove_*  # never carry an e4 removal table into another export (paper_assets picks it up by existence)
if [ $VARIANT = e4 ] && [ -f $R/eval-cxrm/DONE ]; then
  CXRM=""; for i in 0 1 2 3; do CXRM="$CXRM TTO=$R/res-e4-cxrm-$i"; done
  for t in pleural_effusion edema cardiomegaly atelectasis consolidation pneumothorax; do CXRM="$CXRM PRISM=$R/prism-chexpert-rm-$t"; done
  for axis in xrv raddino; do
    table chexpert_remove $axis $R/figures/raddino_gap_chexpert.json $CXRM RadEdit=$R/cxrm-radedit Diffusion=$R/res-cxrm-diffusion LS-xrv=$R/cxrm-latent \
      --methods "TTO|TTO optimised (residual)=Ours" "${M_BASE[@]}"
  done
fi
# related-work analogues (scripts/related_runs.sh): same rows; a separate table call (at most 8 methods per call)
for axis in xrv raddino; do
  table related_add $axis $G $ADD VAE=$R/vae-scm-p19 LS-xrv=$R/baselines-latent-p19 \
    $EST_ADD \
    --methods "TTO|TTO optimised (residual)=Ours" "VAE|linear SCM, VAE latent=Linear SCM, VAE latent" "LS-xrv|AE ridge + cov.=Linear SCM, AE latent" \
              "PROC|TTO optimised (residual)=Procrustes direction" "PROJ|TTO optimised (residual)=Projection direction"
  table related_remove $axis $G $RM \
    VAE=$R/rm-vae-scm-p19 LS-xrv=$R/rm-latent-p19 \
    $EST_RM \
    --methods "TTO|TTO optimised (residual)=Ours" "VAE|linear SCM, VAE latent=Linear SCM, VAE latent" "LS-xrv|AE ridge + cov.=Linear SCM, AE latent" \
              "PROC|TTO optimised (residual)=Procrustes direction" "PROJ|TTO optimised (residual)=Projection direction"
done
# conditioning ridge ("impression, else findings" text; 88% of rows): its own call so it does not shrink the other methods' rows
for axis in xrv raddino; do
  table cond_add $axis $G $ADD COND=$R/res-cond-io-p19 \
    --methods "TTO|TTO optimised (residual)=Ours" "COND|conditioning ridge [radedit, tokens only, depth 0.5] (residual)=Linear SCM, text conditioning"
  table cond_remove $axis $G $RM COND=$R/res-rm-cond-io-p19 \
    --methods "TTO|TTO optimised (residual)=Ours" "COND|conditioning ridge [radedit, tokens only, depth 0.5] (residual)=Linear SCM, text conditioning"
done
# paired contrasts
rm -rf $OUT/contrasts; mkdir -p $OUT/contrasts  # never mix contrasts of two variants
for d in $EF/compare-*/; do n=$(basename $d); [ -f $d/comparison.json ] && cp $d/comparison.json $OUT/contrasts/$n.json; done
# ablations (as run)
mkdir -p $OUT/ablations
for f in encoders regress_s248 estimators_s248 graph text fine steps tto_variants_s8; do
  for a in xrv raddino; do [ -f $R/figures/pareto_${f}_$a.json ] && cp $R/figures/pareto_${f}_$a.json $OUT/ablations/; done
done
# adjustment set in the final setting (scripts/adjustment_runs.sh; e4 only): Pareto data and paired confounding-bias contrasts
if [ $VARIANT = e4 ]; then
  for p in add remove full chexpert; do for a in xrv raddino; do
    [ -f $R/figures/pareto_adjust_${p}_$a.json ] && cp $R/figures/pareto_adjust_${p}_$a.json $OUT/ablations/; done; done
  for d in $R/eval-adjust/*-l0.25 $R/eval-adjust/*-l0.5; do [ -f $d/comparison.json ] && cp $d/comparison.json $OUT/contrasts/adjust-$(basename $d).json; done
fi
# initialisation ablation (scripts/init_ablation.sh; validate split, eot4 setting, addition)
for a in xrv raddino; do [ -f $R/eval-initabl/pareto_add_$a.json ] && cp $R/eval-initabl/pareto_add_$a.json $OUT/ablations/pareto_init_$a.json; done
# CheXOne, per-image distributions, reversibility, mitigation: small summaries
$PY - "$OUT" <<'EOF'
import json, glob, os, sys, statistics as st
from pathlib import Path
import numpy as np, polars as pl
OUT = Path(sys.argv[1]); R = Path(os.environ.get("CFX_RUNS", "runs"))
# CheXOne: pooled over eligible rows per method / direction / strength, and per target
rows = json.load(open(R / os.environ["CHEXONE"]))["rows"]
d = pl.DataFrame([{k: v for k, v in r.items() if "report" not in k and "parsed" not in k} for r in rows]).filter(pl.col("eligible"))
d = d.with_columns(pl.col("setting").str.extract(r"(?:s|d)=([0-9.]+)").alias("strength"))
agg = lambda g: g.agg(pl.len().alias("n"), pl.col("success").mean(), pl.col("other findings changed").mean().alias("other"),  # noqa: E731
                      pl.col("devices changed").mean().alias("devices"), pl.col("xrv shift / gap (setting mean)").mean().alias("level"))
json.dump({"pooled": agg(d.group_by("method", "direction", "strength")).to_dicts(),
           "per target": agg(d.group_by("method", "direction", "target", "strength")).to_dicts()}, open(OUT / "chexone.json", "w"), indent=1)
# per-image |leak| RAD-DINO and LPIPS-Alex at the setting closest to 0.5 of the real XRV gap, p19 add, rows shared by all methods
runs = {"Ours": os.environ["OURS_RUNS"].split(), "RadEdit (masked)": ["baselines-radedit-p19"],
        "SDEdit": ["res-baselines-diffusion-p19-v2"], "DDIM inversion": ["res-baselines-diffusion-p19-v2"], "Latent Shift": ["baselines-latent-p19"],
        "AE ridge + cov.": ["baselines-latent-p19"]}
methods = {"Ours": "TTO optimised (residual)", "RadEdit (masked)": "RadEdit (masked)", "SDEdit": "SDEdit (residual)", "DDIM inversion": "DDIM inversion (residual)",
           "Latent Shift": "latent shift", "AE ridge + cov.": "AE ridge + cov."}
chosen = {}
for lab, rs in runs.items():
    for r in rs:
        e = json.load(open(R / r / "eval.json"))
        for k, v in e["results"].items():
            t = k.split(" | ")[0]
            if v["method"] != methods[lab] or v.get("xrv target shift") is None:
                continue
            g = e["real xrv gap"][t]; g = g[0] if isinstance(g, list) else g
            score = abs(v["xrv target shift"] - 0.5 * g)
            if (lab, t) not in chosen or score < chosen[(lab, t)][0]:
                chosen[(lab, t)] = (score, v["rows"], v["per image"], v["xrv target shift"] / g)
per_image = {}
for t in sorted({t for _, t in chosen}):
    labs = [l for l in runs if (l, t) in chosen]
    shared = set.intersection(*(set(chosen[(l, t)][1]) for l in labs))
    for l in labs:
        _, rws, pi, lvl = chosen[(l, t)]
        idx = [i for i, r in enumerate(rws) if r in shared]
        per_image.setdefault(l, {})[t] = {"level": lvl, "|leak| RAD-DINO": [pi["|leak| RAD-DINO"][i] for i in idx],
                                          "lpips-alex to original": [pi["lpips-alex to original"][i] for i in idx]}
json.dump(per_image, open(OUT / "per_image_p19_add_level05.json", "w"))
# reversibility: residual round trip (ours) vs the baselines' reverse runs; mean over targets per strength
rev = {"Ours": (os.environ["REV_RUNS"].split(), "TTO optimised (reversed, residual)"), "RadEdit (masked)": (["rev-radedit-p19"], "RadEdit (masked) (reversed)"),
       "SDEdit": (["rev-diffusion-p19"], "SDEdit (reversed)"), "DDIM inversion": (["rev-diffusion-p19"], "DDIM inversion (reversed)"),
       "Latent Shift": (["rev-latent-p19"], "latent shift (reversed)"), "AE ridge + cov.": (["rev-latent-p19"], "AE ridge + cov. (reversed)")}
out = {}
for lab, (rs, m) in rev.items():
    by = {}
    for r in rs:
        for k, v in json.load(open(R / r / "eval.json"))["results"].items():
            if v["method"] == m:
                by.setdefault(k.split(" | ")[1].split(" ")[-1], []).append(v)
    out[lab] = {s: {key: st.mean([v[key] for v in vs if v.get(key) is not None]) for key in ("lpips-alex to original", "lpips-alex to original (reference)", "xrv target shift")}
                for s, vs in by.items()}
json.dump(out, open(OUT / "reversibility.json", "w"), indent=1)
# mitigation (v2 majority-only and balanced) + audits
mit = {}
for name, root in (("majority", R / "shortcut-cardio"), ("balanced", R / "shortcut-cardio/balanced")):
    arms = {}
    for f in sorted(root.glob("*-s*/results.json")):
        arm, seed = f.parent.name.rsplit("-s", 1)
        arms.setdefault(arm, []).append(json.load(open(f))["test (balanced)"])
    mit[name] = {"arms": arms, "audit": json.load(open(root / "audit.json")), "summary": (root / "summary.txt").read_text()}
json.dump(mit, open(OUT / "mitigation.json", "w"), indent=1)
print("ok")
EOF
echo "wrote $OUT"
