"""Create an independent architecture snapshot; never edit the original module."""
import hashlib,json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
source=ROOT/'code/00_shared/models/hierarchical_pair_anchor_models_v25.py'
text=source.read_text(encoding='utf-8')
import_line=next(line for line in text.splitlines() if line.startswith('from feature_coefficients import '))
names=[s.strip() for s in import_line.split(' import ',1)[1].split(',') if s.strip() not in ('REGISTRY_SHA256','registry_arrays')]
header='''"""Independent CAMBER copy using unconstrained trainable spatial filters.
Downstream computations are retained from the archived architecture.
See copy_manifest.json for exact source provenance; no original files are loaded.
"""
from __future__ import annotations
import math
from typing import Final
import torch
from torch import nn
from torch.nn import functional as F
from spatial_bank import LearnableSpatialBank as _CoordinatePowerBank
'''
body=text[text.index('EPS: Final'):text.index('def _add_axis(')]
start=body.index('class _CoordinatePowerBank(');end=body.index('class _Head(')
body=body[:start]+body[end:]
body=body.replace('HierarchicalPairAnchorModelV25','CamberLearnableSpatialModel')
body=body.replace("MODEL_FAMILY: Final = 'v25_coordinate_isolated_bidirectional_dual_expert_four_route_four_head_anchor'","MODEL_FAMILY: Final = 'camber_unconstrained_learnable_spatial_copy'")
output=HERE/'architecture.py';output.write_text(header+'from spatial_bank import '+', '.join(names)+'\n'+body,encoding='utf-8')
manifest=dict(source=str(source.relative_to(ROOT)),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),architecture_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),changes=['Replaced fixed coordinate bank with two unconstrained Linear(64,24,bias=False) modules.','Removed registry-file and project-path dependencies.','Retained original downstream operations, role interfaces, calibration and mixture equations.','Removed original fixed-coordinate self-tests; independent verification supplied.'],interpretation='Weight-transferred forward equivalence, not training or independent recovery of the original spatial prior.')
(HERE/'copy_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(output)
