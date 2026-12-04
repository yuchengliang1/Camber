"""Nested block evaluation of FBCSP modality variants and a bimodal Transformer.

Run from the project root. Output is resumable only with identical source/data.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np
import torch
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code" / "02_model_comparison" / "eegnet"))
from eegnet_baselines import load_public_data, classification_metrics, file_sha256
from run_nested_eegnet import make_nested_splits
from run_eegnet_blocks import _seed
from models import FBCSPFusion, BidirectionalTransformer, filter_covariances

EPOCHS = (10, 30, 60)
PAIRS = (6, 12, 24)
SEED = 20261204
FBCSP_CHANNELS = {"fbcsp_eeg": slice(0, 9), "fbcsp_meg": slice(9, 18), "fbcsp": slice(0, 18)}


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def score(y, probability):
    metrics = classification_metrics(y, probability)
    return {"correct": metrics["correct"], "cross_entropy": float(-np.log(np.maximum(probability[np.arange(len(y)), y], 1e-12)).mean())}


def train_transformer(public, train, evaluate, epochs, seed):
    _seed(seed)
    scale = {m: np.maximum(np.sqrt(np.mean(public[m][train].astype(float) ** 2, axis=(0, 2), keepdims=True)), 1e-12).astype("float32") for m in ("eeg", "meg")}
    signals = [torch.from_numpy(np.asarray(public[m] / scale[m], dtype="float32")) for m in ("eeg", "meg")]
    labels = torch.tensor(public["y"], dtype=torch.long)
    model = BidirectionalTransformer()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    generator = np.random.default_rng(seed)
    snapshots = {}
    for epoch in range(1, max(epochs) + 1):
        model.train()
        order = generator.permutation(train)
        for start in range(0, len(order), 30):
            batch = order[start:start + 30]
            optimizer.zero_grad(set_to_none=True)
            logits = model(signals[0][batch], signals[1][batch])
            loss = torch.nn.functional.cross_entropy(logits, labels[batch])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite Transformer training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if epoch in epochs:
            model.eval()
            with torch.no_grad():
                snapshots[epoch] = torch.softmax(model(signals[0][evaluate], signals[1][evaluate]), dim=-1).numpy()
    return snapshots, model, scale


def run_subject(index, args):
    subject = f"sub{index:02d}"
    folder = args.output / subject
    folder.mkdir(parents=True, exist_ok=True)
    data_path = args.source / "data" / subject / "paired_mi.npz"
    public = load_public_data(data_path, 29100 + index)
    plan = make_nested_splits(public["block"])
    stored_plan = json.loads((args.source / "data" / subject / "split.json").read_text())["folds"]
    for derived, stored in zip(plan, stored_plan):
        np.testing.assert_array_equal(derived["test_indices"], stored["test_indices"])
        np.testing.assert_array_equal(derived["train_indices"], stored["train_indices"])
    reference_path = args.source / "results/01_training_validation/full_and_ablations" / subject / "hierarchical_pair_anchor_v25_full/oof_predictions.npz"
    with np.load(reference_path, allow_pickle=False) as reference:
        np.testing.assert_array_equal(reference["y"], public["y"])
        np.testing.assert_array_equal(reference["block"], public["block"])
    metadata = {"data_sha256": file_sha256(data_path), "reference_sha256": file_sha256(reference_path), "source_sha256": {p.name: file_sha256(p) for p in (Path(__file__), HERE / "models.py")}, "epochs": EPOCHS, "csp_pairs": PAIRS, "seed": SEED}
    metadata = json.loads(json.dumps(metadata))
    manifest = folder / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != metadata:
        raise ValueError(f"Source or data changed for {subject}; choose a new output directory.")
    write_json(manifest, metadata)
    covariance = None
    for fold in plan[:args.folds]:
        outer = fold["outer_block"]
        train, test = fold["train_indices"], fold["test_indices"]
        output = folder / f"fold_{outer}"
        output.mkdir(exist_ok=True)
        for method in args.methods:
            done = output / f"{method}.npz"
            if done.exists():
                with np.load(done) as saved:
                    np.testing.assert_array_equal(saved["indices"], test)
                    classification_metrics(public["y"][test], saved["probability"])
                continue
            started = time.monotonic()
            is_fbcsp = method in FBCSP_CHANNELS
            candidates = PAIRS if is_fbcsp else EPOCHS
            records = {candidate: [] for candidate in candidates}
            validation = {candidate: np.full((150, 3), np.nan) for candidate in candidates}
            if is_fbcsp and covariance is None:
                covariance = filter_covariances(public["eeg"], public["meg"])
            selected_covariance = covariance[:, FBCSP_CHANNELS[method]] if is_fbcsp else None
            for inner in fold["inner"]:
                tr, va = inner["train_indices"], inner["validation_indices"]
                seed = SEED + index * 10000 + outer * 100 + inner["validation_block"]
                if is_fbcsp:
                    model = FBCSPFusion()
                    features = model.fit_features(selected_covariance[tr], public["y"][tr])
                    evaluated = model.transform(selected_covariance[va])
                    predictions = {k: model.fit_classifier(features, public["y"][tr], k).predict_features(evaluated) for k in candidates}
                else:
                    predictions, _, _ = train_transformer(public, tr, va, candidates, seed)
                for candidate in candidates:
                    validation[candidate][va] = predictions[candidate]
                    records[candidate].append(score(public["y"][va], predictions[candidate]))
                print(f"{subject} fold={outer} {method} inner={inner['validation_block']} done", flush=True)
            best = min(candidates, key=lambda k: (-sum(r["correct"] for r in records[k]), sum(r["cross_entropy"] for r in records[k]), k))
            write_json(output / f"{method}_selection.json", {"selected": best, "candidates": records, "train_indices": train.tolist(), "test_indices": test.tolist(), "unit": "CSP pairs" if is_fbcsp else "epochs"})
            np.savez_compressed(output / f"{method}_inner_predictions.npz", indices=train, y=public["y"][train], **{str(k): v[train] for k, v in validation.items()})
            if is_fbcsp:
                model = FBCSPFusion()
                features = model.fit_features(selected_covariance[train], public["y"][train])
                model.fit_classifier(features, public["y"][train], best)
                probability = model.predict_features(model.transform(selected_covariance[test]))
                import joblib
                joblib.dump(model, output / f"{method}_model.joblib")
            else:
                predictions, model, scale = train_transformer(public, train, test, (best,), SEED + index * 10000 + outer * 100 + 99)
                probability = predictions[best]
                torch.save({"state_dict": model.state_dict(), "scale": scale, "epochs": best, "fit_indices": train}, output / "transformer_model.pt")
            metrics = classification_metrics(public["y"][test], probability)
            temporary = done.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, indices=test, y=public["y"][test], block=public["block"][test], probability=probability, prediction=probability.argmax(1))
            temporary.replace(done)
            print(json.dumps({"subject": subject, "fold": outer, "method": method, "selected": best, "accuracy": metrics["accuracy_percent"], "seconds": round(time.monotonic()-started, 1)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "local_runs/fbcsp_modalities_20261204")
    parser.add_argument("--subjects", nargs="+", type=int, default=list(range(1, 13)))
    parser.add_argument("--folds", type=int, default=5, choices=range(1, 6))
    parser.add_argument("--methods", nargs="+", choices=(*FBCSP_CHANNELS, "transformer"), default=[*FBCSP_CHANNELS, "transformer"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=2):
        for subject in args.subjects:
            run_subject(subject, args)


if __name__ == "__main__":
    main()
