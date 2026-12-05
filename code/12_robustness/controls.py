"""Isolated robustness controls. The published model and registry are unchanged."""
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.fft import dct

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code/00_shared/models'))
import hierarchical_pair_anchor_models_v25 as base
import feature_coefficients as coefficients

SEEDS=(4101,4102,4103)


def configurations():
    controls={'reference':{}}
    controls['basis_dct']={'basis':'dct'}
    for seed in SEEDS:
        controls[f'basis_random_{seed}']={'basis':'random','design_seed':seed}
        controls[f'index_permutation_{seed}']={'basis':'permuted','design_seed':seed}
    for key,default in [('temporal_scale',1.75),('branch_scale',2.25),('mix_scale',2.25)]:
        for label,factor in [('minus20',.8),('plus20',1.2)]:
            controls[f'{key}_{label}']={key:round(default*factor,6)}
    for scale in (.05,.25,.50):
        controls[f'residual_{scale:.2f}']={'residual_scale':scale}
    controls['free_gates_matched_anchor']={'free_gates':True,'uniform_anchor':False}
    controls['free_gates_uniform_anchor']={'free_gates':True,'uniform_anchor':True}
    return controls


def slots(modality):
    result=[]
    for b in range(2):
        for j in range(2): result.append(('direct_task',(modality,b,j)))
    for e in range(2):
        for b in range(2): result.append(('pair_task',(modality,e,b)))
    for direction in range(2):
        endpoint=coefficients.path_endpoint_for_modality(direction,modality)
        for b in range(2): result.append(('path_task',(direction,endpoint,b)))
    for name,count in [('anchor_task',3),('controller',3),('branch',4),('anchor_route',2)]:
        for j in range(count): result.append((name,(modality,j)))
    assert len(result)==24
    return result


def projection_arrays(config):
    arrays=coefficients.registry_arrays(copy=True)
    kind=config.get('basis','original')
    rng=np.random.default_rng(config.get('design_seed',0))
    perm=rng.permutation(24) if kind=='permuted' else np.arange(24)
    # DCT-II directions over the stored channel order, with DC excluded.
    zero_mean=dct(np.eye(64),type=2,norm='ortho',axis=0)[1:]
    for modality in range(2):
        original=np.stack([arrays[k][ix] for k,ix in slots(modality)])
        if kind=='original': values=original
        elif kind=='permuted': values=original[perm]
        elif kind=='dct': values=zero_mean[:24]*8
        elif kind=='random':
            q,r=np.linalg.qr(rng.normal(size=(63,63)))
            q=q*np.where(np.diag(r)>=0,1.,-1.)[None,:]
            values=(q.T@zero_mean)[:24]*8
        else: raise ValueError(kind)
        np.testing.assert_allclose(values@values.T/64,np.eye(24),atol=1e-10)
        np.testing.assert_allclose(values.mean(1),0,atol=1e-10)
        for (key,ix),row in zip(slots(modality),values): arrays[key][ix]=row
    return arrays,perm


class CachedBank(base._CoordinatePowerBank):
    """Cache only deterministic per-trial features after train-fitted RMS scaling.

    Index views have the original signal shape, allowing the unchanged model
    forward path to run. No labels, across-trial statistics or learned features
    enter this cache. Test features are never used to fit calibration quantities.
    """
    def __init__(self,arrays,eeg,meg):
        super().__init__()
        for key in ('direct_task','pair_task','path_task','anchor_task','controller','branch','anchor_route'):
            getattr(self,key).copy_(torch.as_tensor(arrays[key],dtype=torch.float32))
        self.cache={}
        with torch.no_grad():
            for m,signal in enumerate((eeg,meg)):
                for name in ('direct','pair','anchor','controller','branch','anchor_route'):
                    fn=getattr(base._CoordinatePowerBank,name+'_features')
                    self.cache[(name,m)]=fn(self,signal,m).detach()
                for direction in range(2):
                    self.cache[('path',direction,m)]=base._CoordinatePowerBank.path_features(self,signal,direction,m).detach()
    def take(self,x,key): return self.cache[key][x[:,0,0].long()]
    def direct_features(self,x,m): return self.take(x,('direct',m))
    def pair_features(self,x,m): return self.take(x,('pair',m))
    def anchor_features(self,x,m): return self.take(x,('anchor',m))
    def controller_features(self,x,m): return self.take(x,('controller',m))
    def branch_features(self,x,m): return self.take(x,('branch',m))
    def anchor_route_features(self,x,m): return self.take(x,('anchor_route',m))
    def path_features(self,x,d,m): return self.take(x,('path',d,m))


def index_view(indices):
    return torch.as_tensor(indices,dtype=torch.float32).reshape(-1,1,1).expand(-1,64,1000)


class ControlledModel(base.HierarchicalPairAnchorModelV25):
    def __init__(self,config,dropout=0.):
        super().__init__(dropout=dropout)
        self.control=dict(config)
        if self.control.get('free_gates'):
            # The original two-layer residual is entirely zero-initialized.
            # A free MLP needs nonzero hidden weights to learn input dependence.
            # Zero output layer retains an initial mixing coefficient of 0.5.
            self.anchor_mix_residual[0].reset_parameters()
            torch.nn.init.zeros_(self.anchor_mix_residual[-1].weight)
            torch.nn.init.zeros_(self.anchor_mix_residual[-1].bias)

    def _interaction_weights(self,membership,raw_state):
        if self.control.get('free_gates'):
            return torch.softmax(self.expert_selector_residual(raw_state),dim=-1)
        return super()._interaction_weights(membership,raw_state)

    def _temporal_weights(self,support,state):
        free=self.control.get('free_gates',False)
        public=torch.zeros_like(support) if free else self.control.get('temporal_scale',1.75)*support.clamp_min(base.EPS).log()
        raw=self.temporal_controller_residual(state)
        learned=raw if free else self.control.get('residual_scale',.12)*torch.tanh(raw)
        logits=public+learned
        weights=torch.softmax(logits.transpose(1,2),dim=-1).transpose(1,2)*8
        return weights,logits,public,learned

    def _branch_weights(self,marker):
        value=marker.mean(1); free=self.control.get('free_gates',False)
        public=torch.zeros_like(value) if free else self.control.get('branch_scale',2.25)*self._within_feature_z(value)
        raw=self.branch_marker_residual(value)
        learned=raw if free else self.control.get('residual_scale',.12)*torch.tanh(raw)
        return torch.softmax(public+learned,dim=-1),public,learned

    def _public_structured_weight(self,cue,*,center=None,scale=None):
        center=self.anchor_route_center if center is None else center
        scale=self.anchor_route_scale if scale is None else scale
        z=(cue-center.to(cue))/scale.to(cue).clamp_min(base.CALIBRATION_MIN_SCALE)
        return (.02+.96*torch.sigmoid(self.control.get('mix_scale',2.25)*z)).unsqueeze(-1)

    def _mix_weight(self,eeg,meg):
        cue,marker=self._route_cue(eeg,meg)
        raw=self.anchor_mix_residual(marker.mean(1))
        if self.control.get('free_gates'):
            return torch.sigmoid(raw),marker,torch.zeros_like(raw),raw
        public=self._public_structured_weight(cue)
        residual=self.control.get('residual_scale',.12)*torch.tanh(raw)
        return (public+residual).clamp(.02,.98),marker,public,residual

    def anchor_pretraining_weight(self,eeg,meg):
        if self.control.get('uniform_anchor'): return eeg.new_ones((len(eeg),1))
        return super().anchor_pretraining_weight(eeg,meg)
