"""Strict subject-level 10:10 batches; matched historical floor(N/20) updates."""
import hashlib
import torch
from torch.utils.data import Sampler

class BalancedSubjectBatchSampler(Sampler):
    def __init__(self, labels, batch_size=20, seed=0, fold=0, num_batches=None):
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        if self.labels.ndim != 1 or set(self.labels.tolist()) != {0, 1}:
            raise ValueError("Expected subject-level binary labels 0/1")
        if batch_size != 20:
            raise ValueError("This experiment requires batch size 20")
        self.half = batch_size // 2
        self.groups = [(self.labels == c).nonzero().flatten() for c in (0, 1)]
        self.num_batches = len(self.labels) // batch_size if num_batches is None else num_batches
        if not 0 < self.num_batches <= len(self.labels) // batch_size:
            raise ValueError("Invalid matched update budget")
        if min(map(len, self.groups)) < self.half * self.num_batches:
            raise ValueError("Insufficient unique subjects; oversampling is intentionally disabled")
        self.seed, self.fold, self.epoch = seed, fold, 0
        self.last_indices = []

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + 10000*self.fold + self.epoch)
        pools = [g[torch.randperm(len(g), generator=generator)] for g in self.groups]
        self.last_indices = []
        for step in range(self.num_batches):
            batch = torch.cat([p[step*self.half:(step+1)*self.half] for p in pools])
            batch = batch[torch.randperm(len(batch), generator=generator)].tolist()
            assert len(batch) == 20 and len(set(batch)) == 20
            assert torch.bincount(self.labels[batch], minlength=2).tolist() == [10,10]
            self.last_indices.extend(batch)
            yield batch
        assert len(set(self.last_indices)) == len(self.last_indices)

    def audit(self):
        indices = self.last_indices
        return {"class_counts": torch.bincount(self.labels[indices], minlength=2).tolist(),
                "unique_subjects": len(set(indices)), "sampled_subjects": len(indices),
                "index_sha256": hashlib.sha256(",".join(map(str, indices)).encode()).hexdigest(),
                "epoch_seed": self.seed + 10000*self.fold + self.epoch,
                "replacement": False, "batch_composition": [10,10]}

