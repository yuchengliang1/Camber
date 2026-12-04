"""Verify held-out trials and compare the selected additional baselines."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/09_summary"))
from paired_statistics import exact_signflip, holm


def summarize(source, output, methods, bimodal_results=None):
    participants = []
    trials = []
    selections = {name: [] for name in methods}
    for number in range(1, 13):
        subject = f"sub{number:02d}"
        folder = output / subject
        with np.load(source / "data" / subject / "paired_mi.npz") as data:
            y, block = data["y"], data["block"]
        reference_file = source / "results/01_training_validation/full_and_ablations" / subject / "hierarchical_pair_anchor_v25_full/oof_predictions.npz"
        with np.load(reference_file) as reference:
            np.testing.assert_array_equal(reference["y"], y)
            np.testing.assert_array_equal(reference["block"], block)
            probabilities = {"CAMBER": reference["probability"].copy()}
            assert np.all(reference["covered"])
        for method in selections:
            method_folder = folder
            if bimodal_results is not None and method in ("fbcsp", "transformer"):
                method_folder = bimodal_results / subject
            probability = np.full((150, 3), np.nan)
            covered = np.zeros(150, dtype=int)
            for outer in range(5):
                fold = method_folder / f"fold_{outer}"
                selection = json.loads((fold / f"{method}_selection.json").read_text())
                selections[method].append(selection["selected"])
                with np.load(fold / f"{method}.npz") as saved:
                    indices = saved["indices"]
                    np.testing.assert_array_equal(indices, np.flatnonzero(block == outer))
                    np.testing.assert_array_equal(saved["y"], y[indices])
                    np.testing.assert_array_equal(saved["prediction"], saved["probability"].argmax(1))
                    probability[indices] = saved["probability"]
                    covered[indices] += 1
                np.testing.assert_array_equal(selection["train_indices"], np.flatnonzero(block != outer))
                with np.load(fold / f"{method}_inner_predictions.npz") as inner:
                    np.testing.assert_array_equal(inner["indices"], np.flatnonzero(block != outer))
                    scores = []
                    for candidate in selection["candidates"]:
                        p = inner[candidate]
                        assert p.shape == (120, 3) and np.isfinite(p).all()
                        correct = int((p.argmax(1) == inner["y"]).sum())
                        ce = float(-np.log(np.maximum(p[np.arange(120), inner["y"]], 1e-12)).mean())
                        scores.append((-correct, ce, int(candidate)))
                    assert min(scores)[2] == selection["selected"]
            np.testing.assert_array_equal(covered, np.ones(150, dtype=int))
            assert np.isfinite(probability).all() and np.all(probability >= 0)
            np.testing.assert_allclose(probability.sum(1), 1, atol=1e-6)
            probabilities[method] = probability
            np.savez_compressed(folder / f"{method}_oof.npz", y=y, block=block, probability=probability, prediction=probability.argmax(1), covered=covered)
        for method, p in probabilities.items():
            prediction = p.argmax(1)
            participants.append({"participant": f"P{number:02d}", "method": method, "accuracy_pct": 100 * accuracy_score(y, prediction), "macro_f1": f1_score(y, prediction, average="macro")})
            for i in range(150):
                trials.append({"participant": f"P{number:02d}", "trial_index": i, "block": int(block[i]), "method": method, "label": int(y[i]), "prediction": int(prediction[i]), **{f"probability_{k}": float(p[i, k]) for k in range(3)}})
    with (source / "results/09_summary/subject_accuracy.csv").open(newline="") as stream:
        archived = sorted(csv.DictReader(stream), key=lambda row: int(row["subject"]))
    reference = np.array([r["accuracy_pct"] for r in participants if r["method"] == "CAMBER"])
    np.testing.assert_allclose(reference, [float(row["Full"]) for row in archived], atol=1e-5)
    bootstrap = np.random.default_rng(20261025).integers(0, 12, (10000, 12))
    results = []
    for method in ("CAMBER", *methods):
        values = np.array([r["accuracy_pct"] for r in participants if r["method"] == method])
        delta = reference - values
        result = {"method": method, "mean_accuracy_pct": float(values.mean()), "accuracy_ci95": np.quantile(values[bootstrap].mean(1), [0.025, 0.975]).tolist(), "mean_delta_pp": float(delta.mean()), "paired_ci95_pp": np.quantile(delta[bootstrap].mean(1), [0.025, 0.975]).tolist(), "p_exact": exact_signflip(delta), "participant_macro_f1": float(np.mean([r["macro_f1"] for r in participants if r["method"] == method]))}
        result["selected_counts"] = {str(k): selections[method].count(k) for k in sorted(set(selections[method]))} if method in selections else {}
        results.append(result)
    for result, corrected in zip(results[1:], holm([r["p_exact"] for r in results[1:]])):
        result["p_holm_additional_family"] = corrected
    for name, rows in (("participant_accuracy.csv", participants), ("trial_predictions.csv", trials)):
        with (output / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = {"status": "PASS", "n_subjects": 12, "n_test_trials_per_method": 1800, "bootstrap": "10000 participant resamples, percentile interval, seed 20261025", "test": f"exact paired sign-flip, Holm within the {len(methods)} additional comparisons", "results": results}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "local_runs/fbcsp_modalities_20261204")
    parser.add_argument("--methods", nargs="+", choices=("fbcsp_eeg", "fbcsp_meg", "fbcsp", "transformer"), default=["fbcsp_eeg", "fbcsp_meg", "fbcsp", "transformer"])
    parser.add_argument("--bimodal-results", type=Path, help="Reuse previously evaluated fusion and Transformer predictions.")
    args = parser.parse_args()
    summarize(args.source, args.output, args.methods, args.bimodal_results)
