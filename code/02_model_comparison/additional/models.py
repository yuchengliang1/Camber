"""Two EEG--MEG benchmark adaptations, independent of CAMBER feature routes."""
import numpy as np
from scipy.linalg import eigh
from scipy.signal import cheb2ord, cheby2, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn


def filter_covariances(eeg, meg, fs=250):
    """Nine 4-Hz bands from 4 to 40 Hz, separately for each modality."""
    covariances = []
    for signal in (eeg, meg):
        for low in range(4, 40, 4):
            order, critical = cheb2ord([low, low + 4], [low - 2, low + 6], 3, 30, fs=fs)
            sos = cheby2(order, 30, critical, btype="bandpass", output="sos", fs=fs)
            filtered = sosfiltfilt(sos, signal, axis=-1)
            filtered -= filtered.mean(axis=-1, keepdims=True)
            covariance = filtered @ filtered.transpose(0, 2, 1)
            covariance /= np.trace(covariance, axis1=1, axis2=2)[:, None, None]
            covariances.append(covariance)
    return np.stack(covariances, axis=1)


class FBCSPFusion:
    """OVR CSP with two extreme pairs, MI pair selection and multiclass LDA."""
    def fit_features(self, covariance, y):
        self.filters = []
        identity = np.eye(covariance.shape[-1]) / covariance.shape[-1]
        for band in range(covariance.shape[1]):
            filters = []
            for label in range(3):
                positive = covariance[y == label, band].mean(axis=0)
                negative = covariance[y != label, band].mean(axis=0)
                positive = 0.999 * positive + 0.001 * identity
                negative = 0.999 * negative + 0.001 * identity
                _, vectors = eigh(positive, positive + negative)
                # Adjacent indices form a low/high eigenvalue pair.
                filters.append(vectors[:, [0, -1, 1, -2]].T)
            self.filters.append(np.stack(filters))
        features = self.transform(covariance)
        information = mutual_info_classif(features, y, random_state=20261204)
        pair_score = information.reshape(-1, 2).max(axis=1)
        self.pair_order = np.argsort(-pair_score, kind="stable")
        return features

    def transform(self, covariance):
        blocks = []
        for band, filters in enumerate(self.filters):
            # Normalize with the variance of the four selected filters per OVR task.
            variance = np.einsum("kpc,ncd,kpd->nkp", filters, covariance[:, band], filters)
            normalized = variance / variance.sum(axis=2, keepdims=True)
            blocks.append(np.log(np.maximum(normalized, 1e-12)).reshape(len(covariance), -1))
        return np.concatenate(blocks, axis=1)

    def fit_classifier(self, features, y, pairs):
        self.selected = (2 * self.pair_order[:pairs, None] + np.arange(2)).ravel()
        self.scaler = StandardScaler().fit(features[:, self.selected])
        self.classifier = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        self.classifier.fit(self.scaler.transform(features[:, self.selected]), y)
        return self

    def predict_features(self, features):
        return self.classifier.predict_proba(self.scaler.transform(features[:, self.selected]))


class CrossAttentionBlock(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, 4, dropout=0.2, batch_first=True)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.dropout = nn.Dropout(0.2)
        self.feedforward = nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, width))

    def forward(self, query, context):
        attended, _ = self.attention(query, context, context, need_weights=False)
        hidden = self.norm1(query + self.dropout(attended))
        return self.norm2(hidden + self.dropout(self.feedforward(hidden)))


class BidirectionalTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        # Learn 40 temporal patches and pool them into eight 0.5-s tokens.
        self.encoders = nn.ModuleList([
            nn.Sequential(nn.Conv1d(64, 32, kernel_size=25, stride=25), nn.GELU(), nn.AvgPool1d(5))
            for _ in range(2)
        ])
        self.position = nn.Parameter(torch.zeros(1, 8, 32))
        nn.init.normal_(self.position, std=0.02)
        self.cross = nn.ModuleList([CrossAttentionBlock(), CrossAttentionBlock()])
        self.classifier = nn.Sequential(nn.LayerNorm(64), nn.Dropout(0.2), nn.Linear(64, 3))

    def forward(self, eeg, meg):
        e = self.encoders[0](eeg).transpose(1, 2) + self.position
        m = self.encoders[1](meg).transpose(1, 2) + self.position
        e_context = self.cross[0](e, m)
        m_context = self.cross[1](m, e)
        return self.classifier(torch.cat([e_context.mean(1), m_context.mean(1)], dim=1))
