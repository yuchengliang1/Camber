"""Independent CAMBER copy using unconstrained trainable spatial filters.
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
from spatial_bank import ANCHOR_ROUTE_ANCHOR, ANCHOR_ROUTE_STRUCTURED, BANDS, BRANCHES, BRANCH_EEG, BRANCH_FUSION, BRANCH_MEG, BRANCH_PAIR, CHANNELS, CLASSES, CONTROLLER_MODAL_ROUTE, CONTROLLER_PAIR_EXPERT, CONTROLLER_PATH_DIRECTION, EXPERT_DIFFERENCE, EXPERT_PRODUCT, MODALITY_EEG, MODALITY_MEG, PATH_EEG_TO_MEG, PATH_MEG_TO_EEG, WINDOWS, path_endpoint_for_modality
EPS: Final = 1e-08
SAMPLE_RATE_HZ: Final = 250.0
SAMPLES_PER_WINDOW: Final = 125
TOKEN_DIM: Final = 16
PAIR_TOKEN_DIM: Final = 8
BAND_LIMITS_HZ: Final = ((8.0, 13.0), (18.0, 30.0))
BRANCH_PUBLIC_SCALE: Final = 2.25
TEMPORAL_PUBLIC_SCALE: Final = 1.75
TEMPORAL_RESIDUAL_SCALE: Final = 0.12
EXPERT_RESIDUAL_SCALE: Final = 0.15
MIX_PUBLIC_SCALE: Final = 2.25
MIX_RESIDUAL_SCALE: Final = 0.12
MIX_MIN: Final = 0.02
MIX_RANGE: Final = 0.96
CALIBRATION_MIN_SCALE: Final = 0.04
FULL_VARIANT: Final = 'hierarchical_pair_anchor_v25_full'
NO_BIDIRECTIONAL_PATH_CONTROLLER: Final = 'hierarchical_pair_anchor_v25_no_bidirectional_path_controller'
MATCHED_CONCAT: Final = 'hierarchical_pair_anchor_v25_matched_concat'
UNIFORM_TEMPORAL: Final = 'hierarchical_pair_anchor_v25_uniform_temporal'
FIXED_BRANCH_GATE: Final = 'hierarchical_pair_anchor_v25_fixed_branch_gate'
FIXED_ANCHOR_MIXING: Final = 'hierarchical_pair_anchor_v25_fixed_anchor_mixing'
EEG_ONLY: Final = 'hierarchical_pair_anchor_v25_eeg_only'
MEG_ONLY: Final = 'hierarchical_pair_anchor_v25_meg_only'
STRUCTURED_VARIANTS: Final = (FULL_VARIANT, NO_BIDIRECTIONAL_PATH_CONTROLLER, MATCHED_CONCAT, UNIFORM_TEMPORAL, FIXED_BRANCH_GATE, FIXED_ANCHOR_MIXING)
SINGLE_VARIANTS: Final = (EEG_ONLY, MEG_ONLY)
VARIANTS: Final = STRUCTURED_VARIANTS + SINGLE_VARIANTS
MODEL_FAMILY: Final = 'camber_unconstrained_learnable_spatial_copy'
PRIMARY_ABLATIONS: Final = {'bidirectional_path_controller': NO_BIDIRECTIONAL_PATH_CONTROLLER, 'dual_expert_pair_interaction': MATCHED_CONCAT, 'dynamic_four_route_temporal_pooling': UNIFORM_TEMPORAL, 'adaptive_four_head_aggregation': FIXED_BRANCH_GATE, 'adaptive_anchor_probability_mixing': FIXED_ANCHOR_MIXING}
VARIANT_POLICY: Final = {FULL_VARIANT: {'path_enabled': True, 'controller_enabled': True, 'interaction_mode': 'product_abs_difference', 'temporal_mode': 'controller_dynamic_four_route', 'branch_mode': 'adaptive_marker_only', 'anchor_mixing_mode': 'adaptive_anchor_route_only'}, NO_BIDIRECTIONAL_PATH_CONTROLLER: {'path_enabled': False, 'controller_enabled': False, 'interaction_mode': 'product_abs_difference', 'temporal_mode': 'exact_uniform_without_controller', 'branch_mode': 'adaptive_marker_only', 'anchor_mixing_mode': 'adaptive_anchor_route_only'}, MATCHED_CONCAT: {'path_enabled': True, 'controller_enabled': True, 'interaction_mode': 'matched_eeg_meg_concat', 'temporal_mode': 'controller_dynamic_four_route', 'branch_mode': 'adaptive_marker_only', 'anchor_mixing_mode': 'adaptive_anchor_route_only'}, UNIFORM_TEMPORAL: {'path_enabled': True, 'controller_enabled': True, 'interaction_mode': 'product_abs_difference', 'temporal_mode': 'exact_uniform', 'branch_mode': 'adaptive_marker_only', 'anchor_mixing_mode': 'adaptive_anchor_route_only'}, FIXED_BRANCH_GATE: {'path_enabled': True, 'controller_enabled': True, 'interaction_mode': 'product_abs_difference', 'temporal_mode': 'controller_dynamic_four_route', 'branch_mode': 'exact_quarters', 'anchor_mixing_mode': 'adaptive_anchor_route_only'}, FIXED_ANCHOR_MIXING: {'path_enabled': True, 'controller_enabled': True, 'interaction_mode': 'product_abs_difference', 'temporal_mode': 'controller_dynamic_four_route', 'branch_mode': 'adaptive_marker_only', 'anchor_mixing_mode': 'fixed_outer_train_lambda'}}
CONTROLLER_STATE_KEYS: Final = ('controller_centers', 'controller_scales', 'controller_calibration_fitted')
ANCHOR_MIXING_STATE_KEYS: Final = ('anchor_route_center', 'anchor_route_scale', 'anchor_fixed_lambda', 'anchor_mixing_calibration_fitted')
DETAIL_KEYS: Final = ('direct_eeg_token', 'direct_meg_token', 'pair_token', 'path_eeg_to_meg_residual', 'path_meg_to_eeg_residual', 'fusion_input', 'fusion_token', 'exchange_policy', 'controller_state', 'controller_membership', 'controller_role_support', 'interaction_weights', 'temporal_logits', 'temporal_public_logits', 'temporal_learned_residual', 'temporal_weights', 'branch_marker', 'branch_weights', 'branch_public_logits', 'branch_learned_residual', 'branch_logits', 'anchor_task_feature', 'anchor_route_feature', 'anchor_public_cue', 'anchor_pretraining_weight', 'anchor_fixed_lambda', 'anchor_probability', 'structured_probability', 'mix_weight')
GRAPH_CONTRACT: Final = {}

def parameter_count(model: nn.Module) -> int:
    return sum((parameter.numel() for parameter in model.parameters()))

def trainable_parameter_count(model: nn.Module) -> int:
    return sum((parameter.numel() for parameter in model.parameters() if parameter.requires_grad))

class _Head(nn.Module):

    def __init__(self, features: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(features, 12), nn.Tanh(), nn.Dropout(dropout), nn.Linear(12, CLASSES))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.net(value)

class _AnchorClassifier(nn.Module):

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(12, 16), nn.Tanh(), nn.Linear(16, CLASSES))

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        return self.net(feature)

class _SingleCoordinateModelV25(nn.Module):
    requires_controller_calibration: Final = False
    requires_anchor_mixing_calibration: Final = False
    requires_anchor_pretraining: Final = False

    def __init__(self, modality: int) -> None:
        super().__init__()
        self.modality = int(modality)
        self.coordinates = _CoordinatePowerBank()
        self.classifier = nn.Sequential(nn.Linear(4, 12), nn.Tanh(), nn.Linear(12, CLASSES))

    def forward_with_details(self, eeg: torch.Tensor, meg: torch.Tensor) -> dict[str, torch.Tensor]:
        source = eeg if self.modality == MODALITY_EEG else meg
        token = self.coordinates.direct_features(source, self.modality)
        probability = torch.softmax(self.classifier(token.mean(dim=1)), dim=-1)
        branch = source.new_zeros((len(source), BRANCHES))
        branch[:, BRANCH_EEG if self.modality == MODALITY_EEG else BRANCH_MEG] = 1.0
        return {'log_probability': probability.clamp_min(EPS).log(), 'local_weights': source.new_ones((len(source), WINDOWS, BRANCHES)), 'branch_weights': branch, 'mix_weight': source.new_ones((len(source), 1)), 'structured_probability': probability, 'anchor_probability': probability}

    def forward(self, eeg: torch.Tensor, meg: torch.Tensor) -> torch.Tensor:
        return self.forward_with_details(eeg, meg)['log_probability']

class CamberLearnableSpatialModel(nn.Module):
    requires_controller_calibration: Final = True
    requires_anchor_mixing_calibration: Final = True
    requires_anchor_pretraining: Final = True

    def __init__(self, variant: str=FULL_VARIANT, dropout: float=0.2) -> None:
        super().__init__()
        if variant not in STRUCTURED_VARIANTS:
            raise ValueError(f'Unknown V25 structured variant: {variant}')
        self.variant = str(variant)
        self.coordinates = _CoordinatePowerBank()
        self.eeg_direct_encoder = nn.Sequential(nn.Linear(4, TOKEN_DIM), nn.Tanh(), nn.Dropout(dropout))
        self.meg_direct_encoder = nn.Sequential(nn.Linear(4, TOKEN_DIM), nn.Tanh(), nn.Dropout(dropout))
        self.eeg_pair_encoder = nn.Sequential(nn.Linear(4, PAIR_TOKEN_DIM), nn.Tanh())
        self.meg_pair_encoder = nn.Sequential(nn.Linear(4, PAIR_TOKEN_DIM), nn.Tanh())
        self.product_expert = nn.Sequential(nn.Linear(PAIR_TOKEN_DIM, PAIR_TOKEN_DIM), nn.Tanh())
        self.difference_expert = nn.Sequential(nn.Linear(PAIR_TOKEN_DIM, PAIR_TOKEN_DIM), nn.Tanh())
        self.pair_projection = nn.Sequential(nn.Linear(2 * PAIR_TOKEN_DIM, TOKEN_DIM), nn.Tanh(), nn.Dropout(dropout))
        self.expert_selector_residual = nn.Linear(3, 2)
        self.path_eeg_to_meg = nn.Sequential(nn.Linear(8, TOKEN_DIM), nn.Tanh(), nn.Dropout(dropout))
        self.path_meg_to_eeg = nn.Sequential(nn.Linear(8, TOKEN_DIM), nn.Tanh(), nn.Dropout(dropout))
        self.fusion_projection = nn.Sequential(nn.Linear(2 * TOKEN_DIM, TOKEN_DIM), nn.Tanh(), nn.Dropout(dropout))
        self.temporal_controller_residual = nn.Linear(3, BRANCHES)
        self.branch_marker_residual = nn.Linear(BRANCHES, BRANCHES)
        self.eeg_head = _Head(TOKEN_DIM, dropout)
        self.meg_head = _Head(TOKEN_DIM, dropout)
        self.pair_head = _Head(TOKEN_DIM, dropout)
        self.fusion_head = _Head(TOKEN_DIM, dropout)
        self.anchor = _AnchorClassifier()
        self.anchor_mix_residual = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
        self._anchor_frozen = False
        self.register_buffer('controller_centers', torch.zeros(3, 3), persistent=True)
        self.register_buffer('controller_scales', torch.ones(3), persistent=True)
        self.register_buffer('controller_calibration_fitted', torch.tensor(False), persistent=True)
        self.register_buffer('anchor_route_center', torch.tensor(0.0), persistent=True)
        self.register_buffer('anchor_route_scale', torch.tensor(1.0), persistent=True)
        self.register_buffer('anchor_fixed_lambda', torch.tensor(0.5), persistent=True)
        self.register_buffer('anchor_mixing_calibration_fitted', torch.tensor(False), persistent=True)
        self._initialize_declared_residuals()

    def _initialize_declared_residuals(self) -> None:
        with torch.no_grad():
            for module in (self.expert_selector_residual, self.temporal_controller_residual, self.branch_marker_residual):
                module.weight.zero_()
                module.bias.zero_()
            for parameter in self.anchor_mix_residual.parameters():
                parameter.zero_()

    def train(self, mode: bool=True) -> 'CamberLearnableSpatialModel':
        super().train(mode)
        if self._anchor_frozen:
            self.anchor.eval()
        return self

    @property
    def policy(self) -> dict[str, object]:
        return VARIANT_POLICY[self.variant]

    @staticmethod
    def _weighted_mean(tokens: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return (tokens * weights.unsqueeze(-1)).sum(dim=1) / float(WINDOWS)

    @staticmethod
    def _within_feature_z(value: torch.Tensor) -> torch.Tensor:
        return (value - value.mean(dim=-1, keepdim=True)) / value.var(dim=-1, unbiased=False, keepdim=True).add(EPS).sqrt()

    @staticmethod
    def _centers_and_scales(state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flattened = state.reshape(-1, state.shape[-1])
        centers = torch.quantile(flattened, torch.tensor((0.2, 0.5, 0.8), device=state.device, dtype=state.dtype), dim=0).transpose(0, 1)
        scales = (torch.quantile(flattened, 0.75, dim=0) - torch.quantile(flattened, 0.25, dim=0)).abs()
        return (centers, scales.clamp_min(CALIBRATION_MIN_SCALE))

    def _raw_controller_state(self, eeg: torch.Tensor, meg: torch.Tensor) -> torch.Tensor:
        return self.coordinates.controller_state(eeg, meg)

    def fit_controller_calibration(self, eeg: torch.Tensor, meg: torch.Tensor) -> dict[str, torch.Tensor]:
        state = self._raw_controller_state(eeg, meg).detach()
        (centers, scales) = self._centers_and_scales(state)
        self.controller_centers.copy_(centers)
        self.controller_scales.copy_(scales)
        self.controller_calibration_fitted.fill_(True)
        return self.controller_calibration()

    def load_controller_calibration(self, centers: torch.Tensor, scales: torch.Tensor) -> None:
        if tuple(centers.shape) != (3, 3) or tuple(scales.shape) != (3,):
            raise ValueError((tuple(centers.shape), tuple(scales.shape)))
        self.controller_centers.copy_(centers.to(self.controller_centers))
        self.controller_scales.copy_(scales.to(self.controller_scales).clamp_min(CALIBRATION_MIN_SCALE))
        self.controller_calibration_fitted.fill_(True)

    def controller_calibration(self) -> dict[str, torch.Tensor]:
        if not bool(self.controller_calibration_fitted.item()):
            raise RuntimeError('V25 controller calibration is required before inference')
        return {'centers': self.controller_centers.detach().clone(), 'spreads': self.controller_scales.detach().clone()}

    def _controller_membership(self, raw_state: torch.Tensor) -> torch.Tensor:
        if not bool(self.controller_calibration_fitted.item()):
            raise RuntimeError('V25 controller calibration is required before inference')
        if not bool(self.policy['controller_enabled']):
            return torch.full((*raw_state.shape, 3), 1.0 / 3.0, device=raw_state.device, dtype=raw_state.dtype)
        centers = self.controller_centers.to(raw_state).view(1, 1, 3, 3)
        scales = self.controller_scales.to(raw_state).view(1, 1, 3, 1).clamp_min(CALIBRATION_MIN_SCALE)
        score = -0.5 * ((raw_state.unsqueeze(-1) - centers) / scales).square()
        return torch.softmax(score, dim=-1)

    @staticmethod
    def _role_support(membership: torch.Tensor) -> torch.Tensor:
        pair = membership[..., CONTROLLER_PAIR_EXPERT, 0] + membership[..., CONTROLLER_PAIR_EXPERT, 2]
        eeg = membership[..., CONTROLLER_MODAL_ROUTE, 0]
        meg = membership[..., CONTROLLER_MODAL_ROUTE, 2]
        fusion = membership[..., CONTROLLER_PATH_DIRECTION, 0] + membership[..., CONTROLLER_PATH_DIRECTION, 2]
        return torch.stack((eeg, meg, pair, fusion), dim=-1)

    def _route_cue(self, eeg: torch.Tensor, meg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        marker = self.coordinates.anchor_route_marker(eeg, meg)
        cue = marker[..., ANCHOR_ROUTE_STRUCTURED].mean(dim=1) - marker[..., ANCHOR_ROUTE_ANCHOR].mean(dim=1)
        return (cue, marker)

    def fit_anchor_mixing_calibration(self, eeg: torch.Tensor, meg: torch.Tensor) -> dict[str, torch.Tensor]:
        (cue, _) = self._route_cue(eeg, meg)
        center = cue.detach().mean()
        scale = cue.detach().std(unbiased=False).clamp_min(CALIBRATION_MIN_SCALE)
        public_lambda = self._public_structured_weight(cue, center=center, scale=scale)
        self.anchor_route_center.copy_(center)
        self.anchor_route_scale.copy_(scale)
        self.anchor_fixed_lambda.copy_(public_lambda.detach().mean())
        self.anchor_mixing_calibration_fitted.fill_(True)
        return self.anchor_mixing_calibration()

    def load_anchor_mixing_calibration(self, center: torch.Tensor, scale: torch.Tensor, fixed_lambda: torch.Tensor) -> None:
        self.anchor_route_center.copy_(center.to(self.anchor_route_center))
        self.anchor_route_scale.copy_(scale.to(self.anchor_route_scale).clamp_min(CALIBRATION_MIN_SCALE))
        self.anchor_fixed_lambda.copy_(fixed_lambda.to(self.anchor_fixed_lambda).clamp(MIX_MIN, MIX_MIN + MIX_RANGE))
        self.anchor_mixing_calibration_fitted.fill_(True)

    def set_fixed_anchor_lambda(self, value: float | torch.Tensor) -> None:
        value_tensor = torch.as_tensor(value, dtype=self.anchor_fixed_lambda.dtype, device=self.anchor_fixed_lambda.device)
        if value_tensor.numel() != 1:
            raise ValueError('V25 fixed Anchor lambda must be scalar')
        self.anchor_fixed_lambda.copy_(value_tensor.reshape(()).clamp(MIX_MIN, MIX_MIN + MIX_RANGE))

    def anchor_mixing_calibration(self) -> dict[str, torch.Tensor]:
        if not bool(self.anchor_mixing_calibration_fitted.item()):
            raise RuntimeError('V25 Anchor-route calibration is required before inference')
        return {'center': self.anchor_route_center.detach().clone(), 'scale': self.anchor_route_scale.detach().clone(), 'fixed_structured_mean': self.anchor_fixed_lambda.detach().clone()}

    def _public_structured_weight(self, cue: torch.Tensor, *, center: torch.Tensor | None=None, scale: torch.Tensor | None=None) -> torch.Tensor:
        use_center = self.anchor_route_center if center is None else center
        use_scale = self.anchor_route_scale if scale is None else scale
        z = (cue - use_center.to(cue)) / use_scale.to(cue).clamp_min(CALIBRATION_MIN_SCALE)
        return (MIX_MIN + MIX_RANGE * torch.sigmoid(MIX_PUBLIC_SCALE * z)).unsqueeze(-1)

    def public_anchor_weight(self, eeg: torch.Tensor, meg: torch.Tensor) -> torch.Tensor:
        (cue, _) = self._route_cue(eeg, meg)
        return 1.0 - self._public_structured_weight(cue)

    def anchor_pretraining_weight(self, eeg: torch.Tensor, meg: torch.Tensor) -> torch.Tensor:
        return self.public_anchor_weight(eeg, meg)

    def _interaction_weights(self, membership: torch.Tensor, raw_state: torch.Tensor) -> torch.Tensor:
        if not bool(self.policy['controller_enabled']):
            return torch.full((*raw_state.shape[:2], 2), 0.5, dtype=raw_state.dtype, device=raw_state.device)
        public = torch.stack((membership[..., CONTROLLER_PAIR_EXPERT, 2], membership[..., CONTROLLER_PAIR_EXPERT, 0]), dim=-1).clamp_min(EPS).log()
        residual = EXPERT_RESIDUAL_SCALE * torch.tanh(self.expert_selector_residual(raw_state))
        return torch.softmax(public + residual, dim=-1)

    def _pair_token(self, eeg_pair: torch.Tensor, meg_pair: torch.Tensor, expert_weights: torch.Tensor) -> torch.Tensor:
        a = self.eeg_pair_encoder(eeg_pair)
        b = self.meg_pair_encoder(meg_pair)
        if self.policy['interaction_mode'] == 'product_abs_difference':
            left = self.product_expert(a * b)
            right = self.difference_expert((a - b).abs())
        elif self.policy['interaction_mode'] == 'matched_eeg_meg_concat':
            left = self.product_expert(a)
            right = self.difference_expert(b)
        else:
            raise AssertionError(self.policy['interaction_mode'])
        return self.pair_projection(torch.cat((left * expert_weights[..., :1], right * expert_weights[..., 1:]), dim=-1))

    def _path_residuals(self, eeg: torch.Tensor, meg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        eeg_e2m = self.coordinates.path_features(eeg, PATH_EEG_TO_MEG, MODALITY_EEG)
        meg_e2m = self.coordinates.path_features(meg, PATH_EEG_TO_MEG, MODALITY_MEG)
        meg_m2e = self.coordinates.path_features(meg, PATH_MEG_TO_EEG, MODALITY_MEG)
        eeg_m2e = self.coordinates.path_features(eeg, PATH_MEG_TO_EEG, MODALITY_EEG)
        e2m_input = torch.cat((eeg_e2m, meg_e2m, eeg_e2m * meg_e2m, (eeg_e2m - meg_e2m).abs()), dim=-1)
        m2e_input = torch.cat((meg_m2e, eeg_m2e, meg_m2e * eeg_m2e, (meg_m2e - eeg_m2e).abs()), dim=-1)
        e2m = self.path_eeg_to_meg(e2m_input)
        m2e = self.path_meg_to_eeg(m2e_input)
        if not bool(self.policy['path_enabled']):
            e2m = torch.zeros_like(e2m)
            m2e = torch.zeros_like(m2e)
        policy = torch.ones((len(eeg), WINDOWS, 2), device=eeg.device, dtype=eeg.dtype)
        if not bool(self.policy['path_enabled']):
            policy.zero_()
        return (e2m, m2e, policy)

    def _temporal_weights(self, role_support: torch.Tensor, raw_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.policy['temporal_mode'] in {'exact_uniform', 'exact_uniform_without_controller'}:
            zeros = torch.zeros_like(role_support)
            return (torch.ones_like(role_support), zeros, zeros, zeros)
        public_logits = TEMPORAL_PUBLIC_SCALE * role_support.clamp_min(EPS).log()
        learned = TEMPORAL_RESIDUAL_SCALE * torch.tanh(self.temporal_controller_residual(raw_state))
        logits = public_logits + learned
        weights = torch.softmax(logits.transpose(1, 2), dim=-1).transpose(1, 2) * float(WINDOWS)
        return (weights, logits, public_logits, learned)

    def _branch_weights(self, branch_marker: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.policy['branch_mode'] == 'exact_quarters':
            batch = len(branch_marker)
            fixed = torch.full((batch, BRANCHES), 1.0 / float(BRANCHES), device=branch_marker.device, dtype=branch_marker.dtype)
            zeros = torch.zeros_like(fixed)
            return (fixed, zeros, zeros)
        public = BRANCH_PUBLIC_SCALE * self._within_feature_z(branch_marker.mean(dim=1))
        learned = 0.12 * torch.tanh(self.branch_marker_residual(branch_marker.mean(dim=1)))
        return (torch.softmax(public + learned, dim=-1), public, learned)

    def _anchor_feature(self, eeg: torch.Tensor, meg: torch.Tensor) -> torch.Tensor:
        eeg_feature = self.coordinates.anchor_features(eeg, MODALITY_EEG).mean(dim=1)
        meg_feature = self.coordinates.anchor_features(meg, MODALITY_MEG).mean(dim=1)
        return torch.cat((eeg_feature, meg_feature), dim=-1)

    def anchor_log_probability(self, eeg: torch.Tensor, meg: torch.Tensor) -> torch.Tensor:
        feature = self._anchor_feature(eeg, meg)
        return torch.log_softmax(self.anchor(feature), dim=-1)

    def freeze_anchor(self) -> None:
        self._anchor_frozen = True
        for parameter in self.anchor.parameters():
            parameter.requires_grad_(False)
        self.anchor.eval()

    def _mix_weight(self, eeg: torch.Tensor, meg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not bool(self.anchor_mixing_calibration_fitted.item()):
            raise RuntimeError('V25 Anchor-route calibration is required before inference')
        (cue, marker) = self._route_cue(eeg, meg)
        public = self._public_structured_weight(cue)
        if self.policy['anchor_mixing_mode'] == 'fixed_outer_train_lambda':
            fixed = self.anchor_fixed_lambda.to(dtype=eeg.dtype, device=eeg.device).expand(len(eeg), 1)
            return (fixed, marker, public, torch.zeros_like(fixed))
        residual = MIX_RESIDUAL_SCALE * torch.tanh(self.anchor_mix_residual(marker.mean(dim=1)))
        adaptive = (public + residual).clamp(MIX_MIN, MIX_MIN + MIX_RANGE)
        return (adaptive, marker, public, residual)

    def forward_with_details(self, eeg: torch.Tensor, meg: torch.Tensor) -> dict[str, torch.Tensor]:
        _CoordinatePowerBank._validate(eeg)
        _CoordinatePowerBank._validate(meg)
        raw_state = self._raw_controller_state(eeg, meg)
        membership = self._controller_membership(raw_state)
        reported_state = raw_state if bool(self.policy['controller_enabled']) else torch.zeros_like(raw_state)
        role_support = self._role_support(membership)
        if not bool(self.policy['controller_enabled']):
            role_support = torch.ones_like(role_support)
        eeg_direct = self.eeg_direct_encoder(self.coordinates.direct_features(eeg, MODALITY_EEG))
        meg_direct = self.meg_direct_encoder(self.coordinates.direct_features(meg, MODALITY_MEG))
        expert_weights = self._interaction_weights(membership, raw_state)
        pair_token = self._pair_token(self.coordinates.pair_features(eeg, MODALITY_EEG), self.coordinates.pair_features(meg, MODALITY_MEG), expert_weights)
        (e2m_residual, m2e_residual, exchange_policy) = self._path_residuals(eeg, meg)
        fusion_input = torch.cat((e2m_residual, m2e_residual), dim=-1)
        fusion_token = self.fusion_projection(fusion_input)
        (local_weights, temporal_logits, temporal_public, temporal_learned) = self._temporal_weights(role_support, raw_state)
        summaries = torch.stack((self._weighted_mean(eeg_direct, local_weights[..., BRANCH_EEG]), self._weighted_mean(meg_direct, local_weights[..., BRANCH_MEG]), self._weighted_mean(pair_token, local_weights[..., BRANCH_PAIR]), self._weighted_mean(fusion_token, local_weights[..., BRANCH_FUSION])), dim=1)
        branch_logits = torch.stack((self.eeg_head(summaries[:, BRANCH_EEG]), self.meg_head(summaries[:, BRANCH_MEG]), self.pair_head(summaries[:, BRANCH_PAIR]), self.fusion_head(summaries[:, BRANCH_FUSION])), dim=1)
        branch_marker = self.coordinates.branch_marker(eeg, meg)
        (branch_weights, branch_public, branch_learned) = self._branch_weights(branch_marker)
        structured_probability = torch.softmax((branch_weights.unsqueeze(-1) * branch_logits).sum(dim=1), dim=-1)
        anchor_feature = self._anchor_feature(eeg, meg)
        anchor_probability = torch.softmax(self.anchor(anchor_feature), dim=-1)
        (mix_weight, anchor_route, anchor_public, mix_residual) = self._mix_weight(eeg, meg)
        probability = mix_weight * structured_probability + (1.0 - mix_weight) * anchor_probability
        return {'log_probability': probability.clamp_min(EPS).log(), 'local_weights': local_weights, 'branch_weights': branch_weights, 'mix_weight': mix_weight, 'structured_probability': structured_probability, 'anchor_probability': anchor_probability, 'direct_eeg_token': eeg_direct, 'direct_meg_token': meg_direct, 'pair_token': pair_token, 'path_eeg_to_meg_residual': e2m_residual, 'path_meg_to_eeg_residual': m2e_residual, 'fusion_input': fusion_input, 'fusion_token': fusion_token, 'exchange_policy': exchange_policy, 'controller_state': reported_state, 'controller_membership': membership, 'controller_role_support': role_support, 'interaction_weights': expert_weights, 'temporal_logits': temporal_logits, 'temporal_public_logits': temporal_public, 'temporal_learned_residual': temporal_learned, 'temporal_weights': local_weights, 'branch_marker': branch_marker, 'branch_public_logits': branch_public, 'branch_learned_residual': branch_learned, 'branch_logits': branch_logits, 'anchor_task_feature': anchor_feature, 'anchor_route_feature': anchor_route, 'anchor_public_cue': anchor_public, 'anchor_pretraining_weight': self.anchor_pretraining_weight(eeg, meg), 'anchor_fixed_lambda': self.anchor_fixed_lambda.to(dtype=eeg.dtype, device=eeg.device).expand(len(eeg), 1), 'mix_residual': mix_residual}

    def forward(self, eeg: torch.Tensor, meg: torch.Tensor) -> torch.Tensor:
        return self.forward_with_details(eeg, meg)['log_probability']

def make_model(variant: str=FULL_VARIANT, dropout: float=0.2) -> nn.Module:
    if variant == EEG_ONLY:
        return _SingleCoordinateModelV25(MODALITY_EEG)
    if variant == MEG_ONLY:
        return _SingleCoordinateModelV25(MODALITY_MEG)
    return CamberLearnableSpatialModel(variant=variant, dropout=dropout)

