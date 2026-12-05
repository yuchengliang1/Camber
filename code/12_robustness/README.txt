CAMBER robustness experiments

Run from the project root with the existing Python environment:
python code/12_robustness/verify_controls.py
python code/12_robustness/verify_budget.py
python code/12_robustness/run_controls.py
python code/12_robustness/run_budget_baselines.py
python code/12_robustness/summarize.py
python code/12_robustness/audit_checkpoints.py
python code/12_robustness/audit_budget_checkpoints.py
python code/12_robustness/report.py

Use --subjects and --folds to divide work among processes. Do not assign the same subject/fold to two concurrent processes. Completed controls are reused only with an identical source/data/configuration fingerprint. Interrupted control attempts are retained; a new attempt is written. Baseline folders are isolated from published results.

The protocol.json file defines the contrasts and interpretation. Default output paths are local_runs/robustness_20261205 and local_runs/budget_extension_20261205. Summary files are written under local_runs/robustness_analysis_20261205. Partial cohorts are not reported as complete comparisons. Fixed input features are cached per outer-training scaler; cached and uncached forward outputs and parameter gradients are verified numerically.

This directory does not edit manuscript files, the original coefficient registry, or the existing model implementation. No EEG/MEG recordings are included in the public code. Training data and archived split specifications are required locally.

The checkpoint audit independently replays uncached inputs for every control at two predefined subject/fold pairs. The report contains only complete 12-participant cohorts, exports PDF/SVG/PNG comparisons, and distinguishes new-run reference comparisons from archived-versus-extended baseline comparisons. Budget comparison intervals are descriptive and unadjusted; the separately reported fixed-30 fusion head preserves the original head duration.

The budget checkpoint audit replays all 420 saved outer models (360 EEGNet encoders/fusion classifiers and 60 Transformers), checks training indices, verifies training-only Transformer RMS scaling and decision fusion, and records epoch selection counts and model parameter counts. The fixed-30 secondary head probabilities are retained in prediction files; they do not have separate saved checkpoints and are not included in the 420-model replay count.
