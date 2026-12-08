"""Attach each subject's tract x patch occupancy to the existing datasets.

Wraps the server's AllDaTraining / Tractoembedding objects without changing them:
items become (image, occupancy[58,100], label). The subject of an index is taken from
AllDaTraining.decode_index when present, otherwise the index itself (validation and
clean-train datasets hold one item per subject).
"""
import hashlib
from pathlib import Path
import numpy as np
import torch

from tracts import N_TRACTS, GRID


def load_store(path, expected_sha256=None):
    path = Path(path)
    if expected_sha256 is not None:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected_sha256:
            raise ValueError(f"occupancy hash {digest} != manifest {expected_sha256}")
    data = np.load(path)
    occupancy = data["occupancy"]
    if occupancy.shape[1:] != (N_TRACTS, GRID*GRID):
        raise ValueError(occupancy.shape)
    sums = occupancy.sum(-1)
    if not np.all((np.abs(sums-1) < 1e-4) | (sums == 0)):
        raise ValueError("occupancy rows must be normalised fractions or all zero")
    return {str(s): torch.from_numpy(o.astype(np.float32)) for s, o in zip(data["ids"], occupancy)}


class WithOccupancy(torch.utils.data.Dataset):
    def __init__(self, base, store):
        self.base, self.store = base, store
        missing = {str(s) for s in base.data[:, 0]} - set(store)
        if missing:
            raise KeyError(f"no occupancy for {sorted(missing)[:5]} ({len(missing)} subjects)")

    @property
    def data(self):
        return self.base.data

    def __len__(self):
        return len(self.base)

    def subject(self, index):
        return self.base.decode_index(index)[0] if hasattr(self.base, "decode_index") else index

    def __getitem__(self, index):
        item = self.base[index]
        image, label = item[0], item[1]
        return image, self.store[str(self.base.data[self.subject(index), 0])], label
