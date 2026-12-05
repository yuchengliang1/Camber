"""Training-fold CSP/CCA banks; no archived projection dictionary is imported."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
import torch

ROOT=Path(__file__).resolve().parents[2]
BANDS=((8.,13.),(18.,30.))


def prepare(signals):
    """Trial-local filtering and covariance sufficient statistics, without labels."""
    windows=[];raw_energy=[]
    frequencies=np.fft.rfftfreq(1000,1/250.)
    for x in signals:
        x=np.asarray(x,dtype=np.float64)
        raw_energy.append(np.mean(x*x,axis=-1))
        spectrum=np.fft.rfft(x,axis=-1)
        band=np.stack([np.fft.irfft(spectrum*((frequencies>=lo)&(frequencies<=hi)),n=1000,axis=-1) for lo,hi in BANDS],axis=1)
        w=band.reshape(len(x),2,64,8,125).transpose(0,1,3,2,4)
        windows.append(w-w.mean(axis=-1,keepdims=True))
    covariance=np.stack([w@w.swapaxes(-1,-2)/125. for w in windows],axis=1)
    cross=windows[0]@windows[1].swapaxes(-1,-2)/125.
    return covariance.astype('float32'),cross.astype('float32'),np.stack(raw_energy,axis=1)


def unit_rows(w):
    return w/np.linalg.norm(w,axis=-1,keepdims=True).clip(1e-12)


def canonical(w):
    w=unit_rows(w)
    sign=np.where(np.take_along_axis(w,np.abs(w).argmax(-1)[...,None],axis=-1)>=0,1.,-1.)
    return w*sign


def shrink(c,alpha):
    return (1-alpha)*c+alpha*np.trace(c)/len(c)*np.eye(len(c))


def invsqrt(c):
    d,v=eigh(c);d=d.clip(max(d.max()*1e-10,1e-15))
    return (v/np.sqrt(d))@v.T


def log_power(covariance,weights):
    # covariance: N, modality, band, window, channel, channel.
    p=torch.einsum('nmbtij,mbki,mbkj->nmbtk',covariance,weights,weights)
    p=p.clamp_min(1e-6).log()
    return p.permute(0,1,3,2,4).flatten(-2)  # N, modality, window, features


@dataclass
class Bank:
    scale: np.ndarray
    csp: np.ndarray
    cca: np.ndarray
    mean_csp: np.ndarray
    std_csp: np.ndarray
    mean_cca: np.ndarray
    std_cca: np.ndarray
    train_indices: np.ndarray
    config: dict

    def normalized_covariance(self,covariance):
        scale=self.scale
        return np.asarray(covariance/scale[None,:,None,None,:,None]/scale[None,:,None,None,None,:],dtype='float32')

    def transform(self,covariance):
        cov=torch.from_numpy(self.normalized_covariance(covariance))
        with torch.no_grad():
            a=(log_power(cov,torch.tensor(self.csp))-torch.tensor(self.mean_csp))/torch.tensor(self.std_csp)
            b=(log_power(cov,torch.tensor(self.cca))-torch.tensor(self.mean_cca))/torch.tensor(self.std_cca)
        return cov,a,b


def fit_bank(covariance,cross,raw_energy,y,train,pairs=1,alpha=.1):
    """Every fitted quantity depends exclusively on train indices."""
    train=np.asarray(train,dtype=int)
    scale=np.sqrt(raw_energy[train].mean(0)).clip(1e-12)
    cov=np.asarray(covariance[train],dtype='float64')/scale[None,:,None,None,:,None]/scale[None,:,None,None,None,:]
    pooled=cov.mean(3)
    csp=[];cca=[[],[]]
    for m in range(2):
        by_band=[]
        for b in range(2):
            individual=pooled[:,m,b]
            individual=individual/np.trace(individual,axis1=-2,axis2=-1)[:,None,None].clip(1e-15)
            rows=[]
            for label in range(3):
                cp=shrink(individual[y[train]==label].mean(0),alpha)
                cn=shrink(individual[y[train]!=label].mean(0),alpha)
                _,v=eigh(cp,cp+cn)
                ids=[j for k in range(pairs) for j in (k,63-k)]
                rows.extend(v[:,ids].T)
            by_band.append(canonical(np.array(rows)))
        csp.append(by_band)
    cross_train=np.asarray(cross[train],dtype='float64')/scale[None,0,None,None,:,None]/scale[None,1,None,None,None,:]
    for b in range(2):
        ce=shrink(pooled[:,0,b].mean(0),alpha);cm=shrink(pooled[:,1,b].mean(0),alpha)
        ie,im=invsqrt(ce),invsqrt(cm)
        u,_,vh=np.linalg.svd(ie@cross_train[:,b].mean((0,1))@im,full_matrices=False)
        we,wm=unit_rows(u[:,:2].T@ie),unit_rows(vh[:2]@im)
        sign=np.where(we[np.arange(2),np.abs(we).argmax(1)]>=0,1.,-1.)[:,None]
        cca[0].append(we*sign);cca[1].append(wm*sign)
    csp=np.asarray(csp,dtype='float32');cca=np.asarray(cca,dtype='float32')
    ct=torch.tensor(cov,dtype=torch.float32)
    moments=[]
    for w in (csp,cca):
        with torch.no_grad(): f=log_power(ct,torch.tensor(w)).numpy()
        moments.extend([f.mean((0,2),keepdims=True).astype('float32'),f.std((0,2),keepdims=True).clip(.05).astype('float32')])
    return Bank(scale,csp,cca,*moments,train,dict(pairs=pairs,alpha=alpha,cca_components_per_band=2))
