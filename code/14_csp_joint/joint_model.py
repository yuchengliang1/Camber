"""Joint CSP adaptation with an independent frozen Anchor feature path."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'13_adaptive_projection'))
import torch
from torch import nn
from model import Fusion
from features import log_power


class JointFusion(Fusion):
    def __init__(self, bank, warm_state, mixture, inputs='confidence'):
        super().__init__(bank,False)
        self.load_state_dict(warm_state)
        self.requires_grad_(True); self.anchor.requires_grad_(False)
        self.mode='gates'; self.inputs=inputs; self.mixture=float(mixture)
        self.delta_csp=nn.Parameter(torch.zeros_like(self.csp))
        self.temporal_gate=nn.Linear(2*self.d,4)
        self.branch_gate=nn.Linear(2*self.d,4)
        self.expert_gate=nn.Linear(2*self.d,2)
        self.mixing_gate=nn.Linear(7 if inputs=='confidence_energy' else 5,1)
        for layer in (self.temporal_gate,self.branch_gate,self.expert_gate,self.mixing_gate):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)

    def weights(self):
        return nn.functional.normalize(self.csp+self.delta_csp,dim=-1)

    def penalty(self):
        return (self.weights()-self.csp).square().mean()

    def forward(self,a,b,cov,energy):
        # Anchor always sees ORIGINAL fold-fitted features, never adapted ones.
        with torch.no_grad():
            pa=torch.softmax(self.anchor(torch.cat([a[:,m].mean(1) for m in range(2)],-1)),-1)
        adapted=(log_power(cov,self.weights())-self.mean_csp)/self.std_csp
        ps,_,detail=super().forward(adapted,b)
        entropy=lambda p: -(p*p.clamp_min(1e-8).log()).sum(-1)/1.0986122886681098
        margin=lambda p: p.topk(2,dim=-1).values.diff(dim=-1).neg().squeeze(-1)
        summary=torch.stack((entropy(pa),margin(pa),entropy(ps),margin(ps),.5*(pa-ps).abs().sum(-1)),-1).detach()
        if self.inputs=='confidence_energy':summary=torch.cat((summary,energy),-1)
        initial=summary.new_tensor(self.mixture).logit()
        lam=torch.sigmoid(initial+self.mixing_gate(summary).squeeze(-1))
        p=lam[:,None]*ps+(1-lam[:,None])*pa
        return p,ps,pa,dict(**detail,lam=lam)
