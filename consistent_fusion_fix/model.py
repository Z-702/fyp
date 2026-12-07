"""Full 100-patch cross-attention and a CLS-concatenation residual control."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class RegionResidual(nn.Module):
    def __init__(self, dimension, mode, width=64, heads=2, dropout=.1, gamma_init=.1):
        super().__init__()
        if mode not in ('full_patch','mlp') or not 0 < gamma_init < 1:
            raise ValueError('Invalid interaction configuration')
        self.mode = mode
        self.norms = nn.ModuleList([nn.LayerNorm(dimension) for _ in range(3)])
        self.projections = nn.ModuleList([nn.Linear(dimension,width) for _ in range(3)])
        self.region_identity = nn.Parameter(torch.empty(3,width))
        nn.init.normal_(self.region_identity,std=.02)
        self.gamma_logit = nn.Parameter(torch.tensor(math.log(gamma_init/(1-gamma_init))))
        if mode == 'full_patch':
            self.attention = nn.MultiheadAttention(width,heads,dropout=dropout,batch_first=True)
        else:
            self.mlp = nn.Sequential(nn.Linear(3*width,2*width),nn.GELU(),
                       nn.Dropout(dropout),nn.Linear(2*width,3*width))
        self.output = nn.Linear(width,dimension)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.last_kv_lengths = None

    @property
    def gamma(self):
        return self.gamma_logit.sigmoid()

    def forward(self,cls,patches):
        queries = [self.projections[r](self.norms[r](cls[:,r])) + self.region_identity[r]
                   for r in range(3)]
        if self.mode == 'full_patch':
            memories = [self.projections[r](self.norms[r](patches[:,r])) + self.region_identity[r]
                        for r in range(3)]
            messages, lengths = [], []
            for region in range(3):
                others = [r for r in range(3) if r != region]
                memory = torch.cat([memories[r] for r in others],1)
                lengths.append(memory.shape[1])
                # ALL final tokens, no occupancy pooling or attention mask.
                attended,_ = self.attention(queries[region].unsqueeze(1),memory,memory,
                                           need_weights=False)
                messages.append(attended[:,0])
            self.last_kv_lengths = lengths
            messages = torch.stack(messages,1)
        else:
            messages = self.mlp(torch.cat(queries,-1)).reshape(cls.shape[0],3,-1)
        delta = self.output(messages)
        return cls + self.gamma*delta


class ThreeRegionModel(nn.Module):
    def __init__(self,branches,mode='full_patch',width=64,heads=2,dropout=.1,gamma_init=.1):
        super().__init__()
        self.model_list = nn.ModuleList(branches)
        self.mode = mode
        dimensions = {branch.head.projection.in_features for branch in branches}
        if len(dimensions)!=1:raise ValueError('Final dimensions differ')
        if any(hasattr(branch.head,'dropout') for branch in branches):
            raise ValueError('Preserve the original dropout-zero classifier heads')
        self.cross_region = RegionResidual(dimensions.pop(),mode,width,heads,dropout,gamma_init)

    def place_branches(self):
        # All independent regional branches and Cross on the assigned single GPU.
        self.branch_devices=[torch.device("cuda:0") for _ in range(3)]
        for branch,device in zip(self.model_list,self.branch_devices):branch.to(device)
        self.cross_region.to("cuda:0")
        return self

    def forward(self,inputs,details=False):
        features=[];patches=[];primary=torch.device("cuda:0")
        for region,branch in enumerate(self.model_list):
            device=self.branch_devices[region]
            # Preserve the logical single-GPU RNG stream for DropPath/dropout.
            if device!=primary:
                torch.cuda.set_rng_state(torch.cuda.get_rng_state(primary),device)
            captured=[]
            hook=branch.norm.register_forward_hook(lambda module,args,output:captured.append(output))
            try:branch([x.to(device,non_blocking=True) for x in inputs[region]])
            finally:hook.remove()
            if device!=primary:
                torch.cuda.set_rng_state(torch.cuda.get_rng_state(device),primary)
            tokens=captured[0]
            if tokens.shape[1:]!=(101,1344):raise ValueError(tokens.shape)
            features.append(tokens[:,0].to(primary))
            if self.mode=="full_patch":patches.append(tokens[:,1:].to(primary))
        cls=torch.stack(features,1)
        corrected=self.cross_region(cls,torch.stack(patches,1))
        regional=torch.stack([branch.head.projection(corrected[:,r].to(self.branch_devices[r])).to(primary)
                              for r,branch in enumerate(self.model_list)],1)
        # Return raw logits in both train/eval. Softmax belongs in evaluation.
        fused=regional.mean(1)
        return (fused,regional) if details else fused


def mix_subjects(inputs,labels,alpha,probability,smoothing,rng):
    """Identical to the matched baseline/pooled-patch experiment."""
    coefficient=float(rng.beta(alpha,alpha)) if rng.random()<probability and alpha>0 else 1.
    coefficient=max(coefficient,1-coefficient)
    paired=torch.arange(len(labels)-1,-1,-1)
    targets=F.one_hot(labels,2).float()*(1-smoothing)+smoothing/2
    targets=coefficient*targets+(1-coefficient)*targets[paired]
    if coefficient!=1.:
        inputs=[[coefficient*x+(1-coefficient)*x[paired] for x in scales] for scales in inputs]
    return inputs,targets,coefficient


def soft_cross_entropy(logits,targets):
    return -(targets*logits.log_softmax(-1)).sum(-1).mean()
