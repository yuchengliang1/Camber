CSP joint-training experiment (separate from the manuscript and original model)

1. Run code/09_summary/route_counterfactuals.py --output local_runs/route_counterfactuals_recheck_20261205
2. Read protocol.json. Training choices are locked before outer evaluation.
3. Run run_joint.py --phase select (subjects may be split between workers).
4. Only after all 60 selections exist, run run_joint.py --phase outer.
5. Run summarize_joint.py --replay to recompute all choices and replay 120 models.

Dependencies reuse code/13_adaptive_projection/{features,model,run}. No source changes there.
The static reference is retrained with CSP settings selected by fusion performance.
The joint stage unfreezes structured filters, encoders, heads and gating, while the
Anchor classifier AND its original feature extraction remain frozen. The joint
loss is final-mixture CE + 0.2 structured CE + 0.1 projection-deviation penalty.
Confidence summaries are stop-gradient inputs to the linear mixing gate; final
mixture gradients still train structured probabilities and the gate parameters.
Projection rows are normalized; no Euclidean orthogonalization of CSP is used.
All normalization statistics, including energy, are fitted on training trials.

verify_joint.py uses the separate smoke directory to test initialization identity,
nonzero projection/mixing gradients, frozen Anchor, and exact training invariance
when held-out signals and labels change. It does not select hyperparameters.
The statistical outcome is exploratory because this dataset informed prior work.
No promise of 76% accuracy; no original teacher predictions used as training data.

The gradient clipping value in protocol.json applies to the joint stage; static
pretraining reuses the unchanged AdamW implementation from experiment 13.
The numerical seed 20261206 is a fixed identifier, not a claimed execution date.
Pure Anchor/Structured predictions are reported separately; static mixture search
uses interior values (0.05,0.25,0.5,0.75,0.95) for finite-logit warm starts.
