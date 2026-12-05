"""Unconstrained channel-linear filters, with original CAMBER output interfaces.

No projection dictionary is loaded. The two Linear weights are ordinary trainable
parameters. Conversion initializes them from normalized archived filters, but
forward never normalizes, orthogonalizes or otherwise projects these weights.
"""
import torch
from torch import nn

CHANNELS=64
BANDS=2
WINDOWS=8
BRANCHES=4
CLASSES=3
MODALITY_EEG=0
MODALITY_MEG=1
BRANCH_EEG=0
BRANCH_MEG=1
BRANCH_PAIR=2
BRANCH_FUSION=3
EXPERT_PRODUCT=0
EXPERT_DIFFERENCE=1
PATH_EEG_TO_MEG=0
PATH_MEG_TO_EEG=1
CONTROLLER_PAIR_EXPERT=0
CONTROLLER_MODAL_ROUTE=1
CONTROLLER_PATH_DIRECTION=2
ANCHOR_ROUTE_ANCHOR=0
ANCHOR_ROUTE_STRUCTURED=1

def path_endpoint_for_modality(direction,modality):
    if direction not in (0,1) or modality not in (0,1):raise ValueError((direction,modality))
    return 0 if direction==modality else 1

def slots(modality):
    rows=[]
    for band in range(2):
        for j in range(2):rows.append(('direct_task',(modality,band,j)))
    for expert in range(2):
        for band in range(2):rows.append(('pair_task',(modality,expert,band)))
    for direction in range(2):
        endpoint=path_endpoint_for_modality(direction,modality)
        for band in range(2):rows.append(('path_task',(direction,endpoint,band)))
    for name,count in (('anchor_task',3),('controller',3),('branch',4),('anchor_route',2)):
        rows.extend((name,(modality,j)) for j in range(count))
    assert len(rows)==24
    return rows

class LearnableSpatialBank(nn.Module):
    def __init__(self):
        super().__init__()
        self.filters=nn.ModuleList([nn.Linear(64,24,bias=False) for _ in range(2)])
        freq=torch.fft.rfftfreq(1000,d=1/250.)
        self.register_buffer('band_fft_masks',torch.stack([((freq>=lo)&(freq<=hi)).float() for lo,hi in ((8,13),(18,30))]))

    @staticmethod
    def _validate(values):
        if values.ndim!=3 or tuple(values.shape[1:])!=(64,1000):raise ValueError(tuple(values.shape))

    def spatial_output(self,values,modality):
        self._validate(values)
        spectrum=torch.fft.rfft(values,dim=-1)
        masks=self.band_fft_masks.to(dtype=spectrum.real.dtype,device=values.device)
        filtered=torch.fft.irfft(spectrum.unsqueeze(1)*masks.view(1,2,1,-1),n=1000,dim=-1)
        # N x band x time x channel -> N x band x time x spatial component.
        return self.filters[modality](filtered.transpose(-1,-2)).transpose(-1,-2)

    def all_power(self,values,modality):
        z=self.spatial_output(values,modality).reshape(len(values),2,24,8,125)
        return z.var(dim=-1,unbiased=False).clamp_min(1e-6).log().permute(0,3,1,2)

    def _band_specific(self,values,modality,low,high):
        f=self.all_power(values,modality)
        return torch.cat((f[:,:,0,low],f[:,:,1,high]),dim=-1)

    def direct_features(self,values,modality):return self._band_specific(values,modality,[0,1],[2,3])
    def pair_features(self,values,modality):return self._band_specific(values,modality,[4,6],[5,7])
    def path_features(self,values,direction,modality):return self._band_specific(values,modality,[8+2*direction],[9+2*direction])
    def anchor_features(self,values,modality):return self.all_power(values,modality)[:,:,:,12:15].flatten(-2)
    def controller_features(self,values,modality):return self.all_power(values,modality)[:,:,:,15:18].flatten(-2)
    def branch_features(self,values,modality):return self.all_power(values,modality)[:,:,:,18:22].flatten(-2)
    def anchor_route_features(self,values,modality):return self.all_power(values,modality)[:,:,:,22:24].flatten(-2)

    @staticmethod
    def reduce_bands(features,coordinates):return features.reshape(*features.shape[:-1],2,coordinates).mean(dim=-2)
    def controller_state(self,eeg,meg):
        e=self.reduce_bands(self.controller_features(eeg,0),3);m=self.reduce_bands(self.controller_features(meg,1),3)
        return torch.stack((m[...,0],e[...,1],.5*(e[...,2]+m[...,2])),-1)
    def branch_marker(self,eeg,meg):return .5*(self.reduce_bands(self.branch_features(eeg,0),4)+self.reduce_bands(self.branch_features(meg,1),4))
    def anchor_route_marker(self,eeg,meg):return .5*(self.reduce_bands(self.anchor_route_features(eeg,0),2)+self.reduce_bands(self.anchor_route_features(meg,1),2))

def convert_state(original):
    converted={k:v.detach().clone() for k,v in original.items() if not k.startswith('coordinates.')}
    converted['coordinates.band_fft_masks']=original['coordinates.band_fft_masks'].clone()
    for m in range(2):
        rows=torch.stack([original['coordinates.'+name][ix] for name,ix in slots(m)])
        # Convert once: the old forward normalized each saved row before applying it.
        converted[f'coordinates.filters.{m}.weight']=nn.functional.normalize(rows,dim=-1,eps=1e-8)
    return converted
