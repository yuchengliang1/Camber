Independent CAMBER copy with unconstrained learnable spatial filters

Architecture: EEG Linear(64,24,bias=False), MEG Linear(64,24,bias=False).
No orthogonality, row normalization, QR, Stiefel projection, or fixed dictionary
lookup is performed during forward inference. Filter weights are nn.Parameters.
Original frequency masks, window log variance, feature-port arrangement, encoders,
calibrations, Anchor, gating equations and classifier weights are retained.

This task is weight transfer and forward reproduction ONLY. The normalized old
projection coefficients initialize the new linear weights once. This does not
show that these weights were learned from data or remove their original prior.
All 3072 added spatial parameters remain trainable. No optimization step is run.
The inherited Anchor classifier can remain frozen, but future training of shared
spatial rows would change its features unless its corresponding rows are frozen
or its feature path is duplicated. No future-training policy is claimed here.

Create code snapshot: python code/15_learnable_spatial_copy/create_copy.py
Convert and verify: python code/15_learnable_spatial_copy/convert_and_verify.py
Run standalone inference: python code/15_learnable_spatial_copy/infer.py
  --checkpoint local_runs/learnable_spatial_copy_20261205/sub01/fold_0/model.pt
  --data data/sub01/paired_mi.npz --output local_runs/example_predictions.npz
The inference example predicts every supplied trial; only that checkpoint's
saved evaluation_indices are held-out trials and may enter OOF evaluation.

Converted checkpoints store scaling, train/test indices and source hashes.
Inference needs only architecture.py, spatial_bank.py, infer.py and the converted
checkpoint, not the original feature_coefficients.npz or original model source.
Original data, checkpoints, figures and manuscript are never overwritten.
