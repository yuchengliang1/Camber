"""Four representation branches with neutral aggregation and isolated adapters."""
import copy
import hashlib
import torch
from torch import nn
from features import log_power


def mlp(a,b,c=None):
    layers=[nn.Linear(a,b),nn.Tanh()]
    if c is not None:layers.append(nn.Linear(b,c))
    return nn.Sequential(*layers)


def sparsemax(x):
    shifted=x-x.max(-1,keepdim=True).values
    sorted_x=shifted.sort(descending=True,dim=-1).values
    k=torch.arange(1,x.shape[-1]+1,device=x.device,dtype=x.dtype)
    support=1+k*sorted_x>sorted_x.cumsum(-1)
    size=support.sum(-1,keepdim=True)
    threshold=(sorted_x.cumsum(-1).gather(-1,size-1)-1)/size
    return (shifted-threshold).clamp_min(0)


class Fusion(nn.Module):
    def __init__(self,bank,with_cca=False):
        super().__init__()
        self.with_cca=with_cca;self.mode='static'
        self.d=bank.csp.shape[1]*bank.csp.shape[2]
        self.q=self.d+(4 if with_cca else 0)
        for name in ('csp','cca','mean_csp','std_csp','mean_cca','std_cca'):
            self.register_buffer(name,torch.tensor(getattr(bank,name)))
        self.direct=nn.ModuleList([mlp(self.d,16) for _ in range(2)])
        self.pair_encode=nn.ModuleList([mlp(self.q,8) for _ in range(2)])
        self.product=mlp(8,8);self.difference=mlp(8,8);self.pair_out=mlp(16,16)
        self.direction_encode=nn.ModuleList([mlp(self.q,8) for _ in range(2)])
        self.direction=nn.ModuleList([mlp(32,16) for _ in range(2)])
        self.direction_out=mlp(32,16)
        self.heads=nn.ModuleList([mlp(16,12,3) for _ in range(4)])
        self.branch_logits=nn.Parameter(torch.zeros(4))
        self.anchor=mlp(2*self.d,16,3)
        # Match all shared layers across CSP and CSP+CCA despite different input sizes.
        initial_seed=torch.initial_seed()
        with torch.random.fork_rng(devices=[]):
            for name,module in self.named_modules():
                if isinstance(module,nn.Linear):
                    offset=int.from_bytes(hashlib.sha256(name.encode()).digest()[:4],'little')
                    torch.manual_seed((initial_seed+offset)%(2**63-1));module.reset_parameters()

    def enable(self,mode):
        self.requires_grad_(False);self.mode=mode
        if mode=='projection':
            self.delta_csp=nn.Parameter(torch.zeros_like(self.csp))
            if self.with_cca:self.delta_cca=nn.Parameter(torch.zeros_like(self.cca))
        elif mode=='features':
            self.direct_masks=nn.Parameter(torch.zeros(2,self.d))
            self.pair_masks=nn.Parameter(torch.zeros(2,self.q))
            self.direction_masks=nn.Parameter(torch.zeros(2,self.q))
        elif mode=='gates':
            self.temporal_gate=nn.Linear(2*self.d,4)
            self.branch_gate=nn.Linear(2*self.d,4)
            self.expert_gate=nn.Linear(2*self.d,2)
            for layer in (self.temporal_gate,self.branch_gate,self.expert_gate):
                nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        else:raise ValueError(mode)
        return self

    def updated_features(self,cov):
        w=nn.functional.normalize(self.csp+self.delta_csp,dim=-1)
        a=(log_power(cov,w)-self.mean_csp)/self.std_csp
        if self.with_cca:
            w=nn.functional.normalize(self.cca+self.delta_cca,dim=-1)
            b=(log_power(cov,w)-self.mean_cca)/self.std_cca
        else:b=None
        return a,b

    def forward(self,a,b,cov=None):
        anchor_feature=torch.cat([a[:,m].mean(1) for m in range(2)],dim=-1)
        pa=torch.softmax(self.anchor(anchor_feature),dim=-1)
        if self.mode=='projection':a,b=self.updated_features(cov)
        q=torch.cat((a,b),dim=-1) if self.with_cca else a
        direct=a;pair=q;direction=q
        if self.mode=='features':
            direct=a*(self.d*sparsemax(self.direct_masks))[None,:,None]
            pair=q*(self.q*sparsemax(self.pair_masks))[None,:,None]
            direction=q*(self.q*sparsemax(self.direction_masks))[None,:,None]
        control=torch.cat((a[:,0],a[:,1]),dim=-1)
        expert=control.new_full((*control.shape[:2],2),.5)
        temporal=control.new_full((*control.shape[:2],4),1/8)
        branch=self.branch_logits.expand(len(a),-1)
        if self.mode=='gates':
            expert=torch.softmax(self.expert_gate(control),dim=-1)
            temporal=torch.softmax(self.temporal_gate(control),dim=1)
            branch=branch+self.branch_gate(control.mean(1))
        branch=torch.softmax(branch,dim=-1)
        e,m=[self.pair_encode[i](pair[:,i]) for i in range(2)]
        h3=self.pair_out(torch.cat((self.product(e*m)*expert[...,:1],self.difference((e-m).abs())*expert[...,1:]),dim=-1))
        u,v=[self.direction_encode[i](direction[:,i]) for i in range(2)]
        r1=self.direction[0](torch.cat((u,v,u*v,(u-v).abs()),dim=-1))
        r2=self.direction[1](torch.cat((v,u,u*v,(u-v).abs()),dim=-1))
        hs=[self.direct[i](direct[:,i]) for i in range(2)]+[h3,self.direction_out(torch.cat((r1,r2),dim=-1))]
        z=torch.stack([head((h*temporal[...,i,None]).sum(1)) for i,(head,h) in enumerate(zip(self.heads,hs))],dim=1)
        ps=torch.softmax((z*branch[...,None]).sum(1),dim=-1)
        return ps,pa,dict(temporal=temporal,branch=branch,expert=expert)

    def penalty(self):
        params=[p for p in self.parameters() if p.requires_grad]
        if self.mode=='projection':return sum(p.square().sum() for p in params)/sum(p.numel() for p in params)
        return self.branch_logits.new_tensor(0.)


def clone(model):return copy.deepcopy(model)
