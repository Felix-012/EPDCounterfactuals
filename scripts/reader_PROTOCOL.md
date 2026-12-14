# Reader study: prespecified analysis (fixed before any answers are read)

Single board-certified radiologist, blinded to method, direction and target; random item ids and
order; left/right random; no feedback. Inference is over cases, not readers (single reader).

Every pair shows the original radiograph and the method's final (residual) output; the source
images of the pair block, the realism images, the practice and the control pairs come from
disjoint sets of patients, and the versions of one source are spread across the session. Every
generated image is of a MIMIC p19 official-test patient (RadEdit was trained on p10-p18); real
images without any generator (realism controls, null and longitudinal pairs) come from other
official-test patients.

## Primary outcome (block 2, edit pairs)
Selective edit: the target finding is ticked with the edited side showing more of it (add) or less
of it (remove), and no other difference of any kind is reported (none of the other five findings,
nor projection / positioning, support devices or other). Per method: proportion with a Wilson 95%
CI. Ours vs each baseline: exact McNemar test on the paired outcomes (same source images), Holm
correction over the baselines.

## Secondary outcomes
- Intended change: the target finding ticked on the intended side, other differences allowed
  (proportion, Wilson CI; McNemar ours vs each baseline, Holm).
- Target detected (ticked, any side); correct direction among detected; off-target finding rate
  (any of the other five findings ticked); projection / positioning and support-device change rates.
- Anatomy preservation ("Apart from the differences you marked, how well do the remaining
  anatomical structures match?", 1 very poorly - 5 very well): mean per method; ours vs each
  baseline Wilcoxon signed-rank on the paired scores, Holm.
- Realism (block 1): mean rating per method; AUC of "real" ratings for real vs each method's edited
  images (Mann-Whitney), bootstrap 95% CI (2000 draws). An AUC near 0.5 indicates that this reader's
  ratings showed little separation between real and edited images in this sample.
- Calibration: null pairs (same image twice): false-difference rate. Real longitudinal pairs:
  detection rate of the changing finding (reference for real changes).
- Reliability: intra-rater agreement on repeated pairs: Cohen's kappa for target detection and
  quadratic-weighted kappa for anatomy preservation.
Practice items are excluded from every analysis.
