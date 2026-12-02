"""Blinded single-reader study of chest X-ray counterfactuals: builds a self-contained offline
packet (an HTML viewer + images; no server, no internet, nothing published: MIMIC images must
stay local) and a separate answer key. Analysis: scripts/reader_analysis.py.

Design (after the survey in README "reader study": RoentMod / DeGrave et al. per-finding
checklists, Singla et al. identity question, CompDiff / mammography studies for realism with real
controls, Gifsplanation for paired non-parametric tests):
  Block 1, realism (shown first, before the images become familiar): single images, "real or
    synthetic / edited?" on 5 points: --realism_per_method edited images per method and
    --realism_real unedited test images.
  Block 2, edit pairs: the original radiograph | the method's final (residual) output, left/right
    random. Questions: (1) "Which clinically relevant differences do you see?" checklist (6
    findings, projection / positioning, support devices, other, none), never naming the target;
    for each ticked finding, which side shows MORE of it; (2) "Apart from the differences you
    marked, how well do the remaining anatomical structures match?" (very poorly ... very well).
    Edit pairs: every method on the SAME source images (paired), --per_cell sources per (target,
    direction), add and remove mixed; the versions of a source are spread over the session (each in
    another third, at least --spacing items apart). Controls: --nulls null pairs (one original
    twice: false-difference rate), --longitudinal real same-patient pairs whose finding changes
    between two studies, --repeats unannounced repeats (intra-rater agreement), --practice practice
    pairs first (not scored).
  Cases: RadEdit was trained on MIMIC p10-p18, so every generated image comes from p19 official-test
    patients: realism edits and pair sources from disjoint p19 patients (at most 2 images per
    patient). Images without a generator (realism real images, null and longitudinal pairs) and the
    practice pairs (--practice_run: our method on the full test set) come from other test patients,
    one per patient. Every patient appears in one block only.
Operating point (prespecified, as scripts/reader_packet.py): per method, target and direction the
saved setting whose |mean XRV target shift| is closest to --level x the target's real XRV gap.
Pairs show each method's reference (null edit; the original for residual outputs) and its edit.
Item ids are random; the packet holds no method names. Writes
  <out>/packet/      index.html (viewer, study embedded), images/*.png, README.txt (for the reader)
  <out>/key/         key.csv (item -> method, run, setting, target, direction, row, sides, kind),
                     operating_points.json, PROTOCOL.md (the prespecified analysis)
  python scripts/reader_study.py TTO=<run> ... --methods "TTO|TTO optimised (residual)" "RadEdit|RadEdit (masked) (residual)" ... --out <dir>
"""

import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf_protocol import load_setting  # noqa: E402
from rae_counterfactuals import DATA  # noqa: E402

from cfx.data import CHEXPERT, chexpert_labels, chexpert_uncertain  # noqa: E402

FINDINGS = {"Pleural Effusion": "pleural effusion", "Edema": "pulmonary edema", "Cardiomegaly": "cardiomegaly", "Atelectasis": "atelectasis",
            "Consolidation": "consolidation", "Pneumothorax": "pneumothorax"}  # fmt: skip
VIEWER = Path(__file__).resolve().parent / "reader_viewer.html"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="[label=]<run dir> (judged: eval.json); add and remove runs of a label may be mixed")
    parser.add_argument("--methods", nargs="+", required=True, help='"<label>|<method>" (method names as in eval.json)')
    parser.add_argument("--level", type=float, default=0.8, help="operating point: fraction of the real XRV gap (0.8: close to a typical real positive / negative)")
    parser.add_argument("--directions", nargs="+", default=["add", "remove"])
    parser.add_argument("--per_cell", type=int, default=3, help="source rows per (target, direction), shown by every method")
    parser.add_argument("--spacing", type=int, default=15, help="minimum distance (items) between two pairs showing the same source image")
    parser.add_argument("--realism_per_method", type=int, default=6)
    parser.add_argument("--realism_real", type=int, default=20)
    parser.add_argument("--nulls", type=int, default=10)
    parser.add_argument("--longitudinal", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--practice", type=int, default=3)
    parser.add_argument("--max_per_patient", type=int, default=3, help="p19 images per patient within a block (p19 has few patients)")
    parser.add_argument("--practice_run", help="a run of our method on the full test set (practice pairs from non-p19 patients, residual computed here)")
    parser.add_argument("--practice_setting", default="optimised s=1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if (out / "packet").exists():
        sys.exit(f"{out}/packet exists: use a new directory (a packet must never change after it is sent)")
    (out / "packet" / "images").mkdir(parents=True)
    (out / "key").mkdir(parents=True)
    rng = random.Random(args.seed)

    runs = {}
    for spec in args.runs:
        label, _, path = spec.rpartition("=")
        runs.setdefault(label or Path(path).name, []).append(Path(path).resolve())
    requested = [tuple(spec.split("|", 1)) for spec in args.methods]
    chosen, gap = {}, None  # (label, method, target, direction) -> (run, setting, rows, score, shift)
    for label, method in requested:
        for run in runs[label]:
            data = json.loads((run / "eval.json").read_text())
            gap = gap or data["real xrv gap"]
            for key, r in data["results"].items():
                target, setting = key.split(" | ", 1)
                direction = r.get("direction") or "add"
                if r["method"] != method or r.get("xrv target shift") is None or direction not in args.directions or target not in FINDINGS:
                    continue
                g = gap[target][0] if isinstance(gap[target], (list, tuple)) else gap[target]
                score = abs(r["xrv target shift"] - args.level * g)  # signed towards the intended edit (the judge flips removals), so a wrong-way shift is never preferred
                k = (label, method, target, direction)
                if k not in chosen or score < chosen[k][3]:
                    chosen[k] = (run, setting, r["rows"], score, r["xrv target shift"] / g)
    cells = sorted({(t, d) for (_, _, t, d) in chosen if all((lb, m, t, d) in chosen for lb, m in requested)})
    print(f"cells (target, direction) available for every method: {len(cells)}; left out: "
          f"{sorted({(t, d) for (_, _, t, d) in chosen} - set(cells))}")  # fmt: skip

    records = {}

    def record(k):
        if k not in records:
            run, setting = chosen[k][:2]
            records[k] = load_setting(run, k[2], setting)
        return records[k]

    def image(k, row, which):
        rec, rows = record(k), chosen[k][2]
        return rec[which][rows.index(row), 0].numpy()

    names = iter(rng.sample(range(100000, 999999), 5000))
    key_rows, items = [], []

    def save(img: np.ndarray) -> str:
        name = f"{next(names)}.png"
        Image.fromarray(img).save(out / "packet" / "images" / name)
        return name

    def add_pair(kind, left, right, info, edited_side, block="pairs", practice=False):
        item = {"id": f"P{next(names)}", "block": block, "left": save(left), "right": save(right), "practice": practice}
        items.append(item)
        key_rows.append({"id": item["id"], "kind": kind, "edited side": edited_side, "practice": practice} | info)
        return item

    # ---- case selection: every image (and every patient) is used in one place only. Realism first, then
    # pair sources, practice, null and longitudinal controls, each from patients not drawn before.
    test = pl.read_parquet(DATA / "index.parquet").filter(pl.col("split") == "test").sort("dicom_id")  # saved rows index this frame
    subject_of = test["subject_id"].to_list()
    reserved = {}  # patient -> the block that uses it (a patient is used by one block only)
    per_patient = {}  # (block, patient) -> images taken
    used_images = set()

    def take(pool, n: int, block: str, max_per_patient: int = 1) -> list:
        """n items (rows or (row, ...) tuples) from pool: images not used before, patients free or already
        this block's, at most max_per_patient images per patient; reserves them for the block."""
        chosen_rows = []
        for item in rng.sample(sorted(pool), len(pool)):
            if len(chosen_rows) == n:
                break
            row = item[0] if isinstance(item, tuple) else item
            patient = subject_of[row]
            if row in used_images or reserved.get(patient, block) != block or per_patient.get((block, patient), 0) >= max_per_patient:
                continue
            reserved[patient] = block
            per_patient[(block, patient)] = per_patient.get((block, patient), 0) + 1
            used_images.add(row)
            chosen_rows.append(item)
        if len(chosen_rows) < n:
            print(f"warning: {block}: only {len(chosen_rows)} of {n} cases available")
        return chosen_rows

    p19 = set(test.with_row_index("row").filter(pl.col("subject_id") // 1_000_000 == 19)["row"].to_list())
    clean_real = [r for r in range(len(test)) if r not in p19 and test["view"][r] in ("AP", "PA")]  # real images: no generator involved

    def real_image(row: int) -> np.ndarray:
        return np.asarray(Image.open(DATA / test["path"][row]).convert("L"))

    def original_of(k, row):
        """The original radiograph; for residual outputs the method's reference must be exactly it."""
        orig, ref = image(k, row, "original"), image(k, row, "reference")
        if not np.array_equal(orig, ref):
            sys.exit(f"{k}: reference differs from the original (not a residual output); pairs show original vs final output")
        return orig

    source_of = {}  # item id -> source image row (for spreading versions of one source)
    singles = []
    first = (requested[0][0], requested[0][1])
    for row in take(clean_real, args.realism_real, "realism real"):  # unedited test images of other (non-p19) patients
        item = {"id": f"S{next(names)}", "block": "realism", "image": save(real_image(row)), "practice": False}
        singles.append(item)
        key_rows.append({"id": item["id"], "kind": "realism real", "label": "", "method": "real (unedited)", "target": "", "direction": "", "row": row})

    # block 2: paired edits, every method on the same source rows; original vs final output
    pair_items = []
    for target, direction in cells:
        keys = [(lb, m, target, direction) for lb, m in requested]
        shared = sorted(set.intersection(*(set(chosen[k][2]) for k in keys)))
        for row in take(shared, args.per_cell, "pairs", args.max_per_patient):
            for k in keys:
                run, setting, _, _, shift = chosen[k]
                orig, edit = original_of(k, row), image(k, row, "edited")
                right_is_edit = rng.random() < 0.5
                left, right = (orig, edit) if right_is_edit else (edit, orig)
                info = {"label": k[0], "method": k[1], "run": str(run), "setting": setting, "target": target, "direction": direction, "row": row,
                        "achieved shift / gap (setting mean)": round(shift, 3)}  # fmt: skip
                item = add_pair("edit", left, right, info, "right" if right_is_edit else "left")
                source_of[item["id"]] = row
                pair_items.append(item)
    # block 1: realism edits, from p19 patients the pair block did not use (drawn after it: the pairs carry the primary outcome)
    for label, method in requested:
        pool = [(r, t, d) for (t, d) in cells for r in chosen[(label, method, t, d)][2]]
        for row, target, direction in take(pool, args.realism_per_method, "realism edited", args.max_per_patient):
            k = (label, method, target, direction)
            item = {"id": f"S{next(names)}", "block": "realism", "image": save(image(k, row, "edited")), "practice": False}
            singles.append(item)
            key_rows.append({"id": item["id"], "kind": "realism edited", "label": label, "method": method, "run": str(chosen[k][0]), "setting": chosen[k][1],
                             "target": target, "direction": direction, "row": row})  # fmt: skip
    # practice pairs (not scored): our method, random side, own patients
    practice = []
    if args.practice and args.practice_run:
        for target in rng.sample(sorted(FINDINGS), min(args.practice, len(FINDINGS))):
            rec = load_setting(Path(args.practice_run), target, args.practice_setting)
            rows = [r for r in rec["rows"] if r not in p19]
            for row in take(rows, 1, "practice"):
                i = rec["rows"].index(row)
                orig = rec["original"][i, 0].numpy().astype(np.int16)
                edit = np.clip(orig + rec["edited"][i, 0].numpy().astype(np.int16) - rec["reference"][i, 0].numpy().astype(np.int16), 0, 255).astype(np.uint8)  # residual
                right_is_edit = rng.random() < 0.5
                left, right = (orig.astype(np.uint8), edit) if right_is_edit else (edit, orig.astype(np.uint8))
                practice.append(add_pair("practice", left, right, {"label": "practice", "method": args.practice_setting, "target": target, "direction": "add", "row": row},
                                         "right" if right_is_edit else "left", practice=True))  # fmt: skip
    # null pairs: one original twice (false-difference rate)
    nulls = []
    for row in take(clean_real, args.nulls, "null"):  # one real (non-p19) image twice
        orig = real_image(row)
        item = add_pair("null", orig, orig.copy(), {"target": "", "direction": "", "row": row, "label": "", "method": "null pair"}, "none")
        source_of[item["id"]] = ("null", row)
        nulls.append(item)
    # longitudinal real pairs: same patient and view, the finding absent in one study and present in another (unused patients)
    index = test.filter(pl.col("view").is_in(["AP", "PA"]) & (pl.col("subject_id") // 1_000_000 != 19))  # real images: non-p19 patients
    lab, unc = chexpert_labels(index["study_id"].to_list()), chexpert_uncertain(index["study_id"].to_list())
    candidates = []
    for target in FINDINGS:
        j = CHEXPERT.index(target)
        f = index.with_columns(pl.Series("y", lab[:, j].tolist()), pl.Series("u", unc[:, j].tolist())).filter(~pl.col("u"))
        for (subject, view), g in f.group_by(["subject_id", "view"]):
            neg, pos = g.filter(pl.col("y") == 0), g.filter(pl.col("y") == 1)
            if len(neg) and len(pos) and subject not in reserved:
                candidates.append((target, subject, view, neg.sort("dicom_id").row(0, named=True), pos.sort("dicom_id").row(0, named=True)))
    longitudinal = []
    for target, subject, view, neg, pos in rng.sample(sorted(candidates, key=lambda c: (c[0], c[1], c[2])), len(candidates)):
        if len(longitudinal) == args.longitudinal:
            break
        if subject in reserved:
            continue
        reserved[subject] = "longitudinal"
        a = np.asarray(Image.open(DATA / neg["path"]).convert("L"))
        b = np.asarray(Image.open(DATA / pos["path"]).convert("L"))
        right_pos = rng.random() < 0.5
        left, right = (a, b) if right_pos else (b, a)
        longitudinal.append(add_pair("longitudinal", left, right, {"target": target, "label": "", "method": "real longitudinal pair", "row": "",
                                                                   "direction": "real change", "dicom_negative": neg["dicom_id"], "dicom_positive": pos["dicom_id"]},
                                     "right" if right_pos else "left"))  # fmt: skip

    # ---- order. Pair block: the versions of a source go to different thirds (segments) of the session,
    # then a repair pass keeps any two items showing the same source at least --spacing apart.
    n_seg = max(len(requested), 1)
    segments = [[] for _ in range(n_seg)]
    by_source = {}
    for item in pair_items:
        by_source.setdefault(source_of[item["id"]], []).append(item)
    for versions in by_source.values():
        for seg, item in zip(rng.sample(range(n_seg), n_seg), rng.sample(versions, len(versions))):
            segments[seg].append(item)
    for item in nulls + longitudinal:
        segments[rng.randrange(n_seg)].append(item)
    for seg in segments:
        rng.shuffle(seg)
    scored = [item for seg in segments for item in seg]
    src = lambda item: source_of.get(item["id"])  # noqa: E731

    def violations(seq):
        last, bad = {}, []
        for i, item in enumerate(seq):
            sid = src(item)
            if sid is not None and sid in last and i - last[sid] < args.spacing:
                bad.append(i)
            if sid is not None:
                last[sid] = i
        return bad

    for _ in range(5000):
        bad = violations(scored)
        if not bad:
            break
        i, j = bad[0], rng.randrange(len(scored))
        scored[i], scored[j] = scored[j], scored[i]
    if violations(scored):
        print(f"warning: {len(violations(scored))} items closer than {args.spacing} to another version of their source")
    repeats = []
    for orig in rng.sample(pair_items, min(args.repeats, len(pair_items))):  # unannounced repeats: same images and sides, later in the session
        item = {"id": f"P{next(names)}", "block": "pairs", "left": orig["left"], "right": orig["right"], "practice": False}
        source_of[item["id"]] = source_of[orig["id"]]
        info = next(r for r in key_rows if r["id"] == orig["id"])
        key_rows.append(info | {"id": item["id"], "kind": "repeat", "repeat of": orig["id"]})
        pos = scored.index(orig)
        spots = [p for p in range(pos + 20, len(scored) + 1) if not violations(scored[:p] + [item] + scored[p:])]
        scored.insert(rng.choice(spots) if spots else len(scored), item)
        repeats.append(item)
    rng.shuffle(singles)
    order = singles + practice + scored
    study = {"title": "Chest X-ray reader study", "version": out.name, "findings": list(FINDINGS.values()), "items": order}
    html = VIEWER.read_text().replace("/*__STUDY__*/null", json.dumps(study))
    (out / "packet" / "index.html").write_text(html)
    shutil.copy(Path(__file__).resolve().parent / "reader_README.txt", out / "packet" / "README.txt")
    fields = sorted({k for r in key_rows for k in r}, key=lambda k: ["id", "kind", "label", "method", "target", "direction", "row", "edited side"].index(k)
                    if k in ["id", "kind", "label", "method", "target", "direction", "row", "edited side"] else 99)  # fmt: skip
    with open(out / "key" / "key.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(key_rows)
    (out / "key" / "operating_points.json").write_text(json.dumps({f"{k[0]}|{k[1]}|{k[2]}|{k[3]}": {"run": str(v[0]), "setting": v[1], "shift / gap": v[4]}
                                                                   for k, v in chosen.items()}, indent=1))  # fmt: skip
    shutil.copy(Path(__file__).resolve().parent / "reader_PROTOCOL.md", out / "key" / "PROTOCOL.md")
    print(f"patients used: {len(reserved)} ({sum(subject_of[r] // 1_000_000 == 19 for r in used_images)} p19 images); realism block: {len(singles)} images; pair block: {len(practice)} practice + {len(pair_items)} edit pairs ({len(requested)} methods x "
          f"{len(cells)} cells x {args.per_cell}) + {len(nulls)} null + {len(longitudinal)} longitudinal + {len(repeats)} repeats -> {out}")  # fmt: skip


if __name__ == "__main__":
    main()
