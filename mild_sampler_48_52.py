"""Mild subject balancing: ALS48%/Normal52%, exact every five full epochs."""
import hashlib
import torch
from torch.utils.data import Sampler

class BalancedSubjectBatchSampler(Sampler):
    def __init__(self, labels, batch_size=20, seed=0, fold=0, num_batches=None):
        self.labels=torch.as_tensor(labels,dtype=torch.long)
        if self.labels.ndim!=1 or set(self.labels.tolist())!={0,1}:
            raise ValueError("Expected unique-subject binary labels, Normal=0 and ALS=1")
        if batch_size!=20:raise ValueError("This experiment requires effective batch20")
        self.groups=[(self.labels==c).nonzero().flatten() for c in (0,1)]
        self.full_batches=len(self.labels)//20
        if self.full_batches!=8:raise ValueError("Expected historical eight updates per epoch")
        self.num_batches=self.full_batches if num_batches is None else num_batches
        if not 0<self.num_batches<=self.full_batches:raise ValueError("Invalid update budget")
        # At most84 controls and77 ALS per epoch. No replacement is needed.
        if len(self.groups[0])<84 or len(self.groups[1])<77:
            raise ValueError("Insufficient unique subjects for mild balancing without replacement")
        self.seed,self.fold,self.epoch=seed,fold,0
        self.last_indices=[];self.last_als_per_batch=[]

    def set_epoch(self,epoch):
        self.epoch=epoch

    def __len__(self):
        return self.num_batches

    def als_count(self,step):
        absolute=self.epoch*self.full_batches+step
        return (48*20*(absolute+1))//100-(48*20*absolute)//100

    def expected_counts(self):
        als=sum(self.als_count(s) for s in range(self.num_batches))
        return [20*self.num_batches-als,als]

    def __iter__(self):
        generator=torch.Generator().manual_seed(self.seed+10000*self.fold+self.epoch)
        pools=[g[torch.randperm(len(g),generator=generator)] for g in self.groups]
        cursors=[0,0];self.last_indices=[];self.last_als_per_batch=[]
        for step in range(self.num_batches):
            nals=self.als_count(step);counts=[20-nals,nals]
            assert nals in (9,10)
            batch=torch.cat([pools[c][cursors[c]:cursors[c]+counts[c]] for c in (0,1)])
            cursors=[cursors[c]+counts[c] for c in (0,1)]
            batch=batch[torch.randperm(len(batch),generator=generator)].tolist()
            assert len(batch)==20 and len(set(batch))==20
            assert torch.bincount(self.labels[batch],minlength=2).tolist()==counts
            self.last_indices.extend(batch);self.last_als_per_batch.append(nals)
            yield batch
        assert len(set(self.last_indices))==len(self.last_indices)
        assert torch.bincount(self.labels[self.last_indices],minlength=2).tolist()==self.expected_counts()

    def audit(self):
        indices=self.last_indices
        return {"class_counts":torch.bincount(self.labels[indices],minlength=2).tolist(),
                "unique_subjects":len(set(indices)),"sampled_subjects":len(indices),
                "index_sha256":hashlib.sha256(",".join(map(str,indices)).encode()).hexdigest(),
                "epoch_seed":self.seed+10000*self.fold+self.epoch,"replacement":False,
                "als_per_batch":self.last_als_per_batch,"target_als_fraction":.48,
                "observed_als_fraction":sum(self.labels[indices]).item()/len(indices)}

