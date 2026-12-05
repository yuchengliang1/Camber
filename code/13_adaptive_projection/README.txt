Fold-fitted statistical projection experiments

These are independent experimental models, not a replacement for the published CAMBER implementation or manuscript. No fixed projection registry or archived CAMBER model is loaded.

Run from the project root:
python code/13_adaptive_projection/verify.py
python code/13_adaptive_projection/run.py
python code/13_adaptive_projection/summarize.py --replay

The numerical environment requires NumPy, SciPy, scikit-learn, PyTorch, joblib and threadpoolctl. Training requires the existing local data/subNN/paired_mi.npz files. Recordings and checkpoints are not included in the public code.

The default final output is local_runs/adaptive_projection_20261205_final. Reports go to local_runs/adaptive_projection_analysis_20261205. The directory without the _final suffix contains a superseded implementation-validation run, explicitly excluded from final reporting. Smoke tests require separate output paths containing "smoke".

Use --subjects and --folds to divide nonoverlapping tasks across processes. Source/data fingerprints prevent resuming changed training code. Intermediate fits, banks, all inner predictions, candidate choices, outer models and trial-level probabilities are retained. result.json marks a completed outer evaluation.

Read protocol.json for the predefined sequential selection policy. Statistical fitting and feature normalization are repeated inside each inner training partition. A matched CSP-LDA comparison controls the candidate feature pool. CSP and CSP+CCA use matching initialization of common layers and identical Anchor pretraining. Adapter candidates include zero updates. Projection, feature weighting and aggregation adapters are tested separately with the base model frozen; final probability mixing is a validation-selected constant. The experiment does not test a global Sinkhorn permutation or unconstrained end-to-end optimization.

Verification tests held-out signal/label perturbation invariance, equivalence of covariance and waveform power extraction, initial function preservation, nonzero finite adapter gradients, common-layer initialization and Anchor equivalence. Final summarization recomputes every selection, checks all held-out trial coverage, and can independently replay all 300 saved outer neural models and 60 LDA fits. Participant-level bootstrap intervals and five predefined paired comparisons with Holm adjustment are reported only after all 60 folds are complete.
