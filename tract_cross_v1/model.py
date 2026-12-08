"""Three-region MViT wrapper with selectable cross-region interaction.

Modes
-----
none        No interaction. Late fusion of the three regional CLS heads only.
full_patch  Legacy 100-patch Cross (CLS reads the other regions' 200 patch tokens),
            kept byte-for-byte in behaviour for ablation, including the gamma gate.
tract       Tract-token Cross (new). Patch tokens are pooled into anatomical tract
            tokens with each subject's own tract x patch occupancy; every regional
            CLS reads the other regions' tract tokens, explicit left/right asymmetry
            tokens of homologous tracts, and a learnable null token.

Training objective (all modes): CE on the mean of regional logits plus
``aux_weight`` x mean regional CE. The auxiliary term makes each head's bias and
scale identifiable, so the Left/Right Cross paths can no longer be cancelled out
by compensating offsets between heads.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

from tracts import BILATERAL, N_PAIR, N_TRACTS, REGION_SLICES, TRACT_ORDER

REGIONS = ("commissural", "left", "right")


class LegacyPatchCross(nn.Module):
    """Unchanged full 100-patch Cross from consistent_fusion_fix/model.py."""

    def __init__(self, dimension, width=64, heads=2, dropout=.1, gamma_init=.1):
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(dimension) for _ in range(3)])
        self.projections = nn.ModuleList([nn.Linear(dimension, width) for _ in range(3)])
        self.region_identity = nn.Parameter(torch.empty(3, width))
        nn.init.normal_(self.region_identity, std=.02)
        self.gamma_logit = nn.Parameter(torch.tensor(math.log(gamma_init/(1-gamma_init))))
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.output = nn.Linear(width, dimension)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.last_kv_lengths = None
        self.last_attention = None

    @property
    def gamma(self):
        return self.gamma_logit.sigmoid()

    def forward(self, cls, patches, occupancy=None, record=False):
        queries = [self.projections[r](self.norms[r](cls[:, r])) + self.region_identity[r] for r in range(3)]
        memories = [self.projections[r](self.norms[r](patches[:, r])) + self.region_identity[r] for r in range(3)]
        messages, lengths, shares = [], [], []
        for region in range(3):
            others = [r for r in range(3) if r != region]
            memory = torch.cat([memories[r] for r in others], 1)
            lengths.append(memory.shape[1])
            attended, weights = self.attention(queries[region].unsqueeze(1), memory, memory,
                                               need_weights=record, average_attn_weights=True)
            messages.append(attended[:, 0])
            if record:
                w = weights[:, 0]  # B x 200
                shares.append({REGIONS[others[0]]: w[:, :100].sum(-1), REGIONS[others[1]]: w[:, 100:].sum(-1)})
        self.last_kv_lengths = lengths
        self.last_attention = shares if record else None
        return cls + self.gamma*self.output(torch.stack(messages, 1))


class TractCross(nn.Module):
    """Tract-token cross-region interaction.

    occupancy: B x 58 x 100, row t = fraction of tract t's fibres (in the subject's
    da-full 320 image) whose pixel falls in final-grid patch p (0 rows = tract absent).
    Rows follow tracts.TRACT_ORDER: 8 commissural, 25 left, 25 right, with left[k]
    and right[k] homologous.
    """

    def __init__(self, dimension, width=64, heads=2, dropout=.1, asymmetry=True):
        super().__init__()
        self.asymmetry = asymmetry
        self.norms = nn.ModuleList([nn.LayerNorm(dimension) for _ in range(3)])
        self.projections = nn.ModuleList([nn.Linear(dimension, width) for _ in range(3)])
        self.region_query = nn.Parameter(torch.empty(3, width))
        self.tract_embedding = nn.Parameter(torch.empty(N_TRACTS, width))
        self.null_token = nn.Parameter(torch.empty(1, width))
        for p in (self.region_query, self.tract_embedding, self.null_token):
            nn.init.normal_(p, std=.02)
        if asymmetry:
            self.asymmetry_projection = nn.Linear(width, width)
            self.asymmetry_embedding = nn.Parameter(torch.empty(N_PAIR, width))
            nn.init.normal_(self.asymmetry_embedding, std=.02)
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        # Zero-initialised residual: training starts exactly at the no-interaction model.
        # No separate gamma: it would only duplicate the scale of this projection.
        self.output = nn.Linear(width, dimension)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.last_kv_lengths = None
        self.last_attention = None

    def memory_labels(self, region):
        """Names of the key/value tokens the given region's CLS reads, in order."""
        labels = [n for r in range(3) if r != region for n in TRACT_ORDER[REGION_SLICES[r]]]
        if self.asymmetry:
            labels += [f"asym_{n}" for n in BILATERAL]
        return labels + ["null"]

    def tract_tokens(self, patches, occupancy):
        contents, present = [], []
        for r, sl in enumerate(REGION_SLICES):
            features = self.projections[r](self.norms[r](patches[:, r]))            # B x 100 x w
            weights = occupancy[:, sl].to(features.dtype)                            # B x T_r x 100
            mass = weights.sum(-1, keepdim=True)
            contents.append(torch.bmm(weights/mass.clamp_min(1e-8), features))       # B x T_r x w
            present.append(mass[..., 0] > 0)
        return contents, present

    def forward(self, cls, patches, occupancy, record=False):
        if occupancy is None:
            raise ValueError("tract mode needs the tract x patch occupancy")
        batch = cls.shape[0]
        contents, present = self.tract_tokens(patches, occupancy)
        groups = {}   # name -> (tokens, valid)
        for r, sl in enumerate(REGION_SLICES):
            groups[REGIONS[r]] = (contents[r] + self.tract_embedding[sl], present[r])
        if self.asymmetry:
            difference = contents[1] - contents[2]                                   # left[k] - right[k]
            groups["asymmetry"] = (self.asymmetry_projection(difference) + self.asymmetry_embedding,
                                   present[1] & present[2])
        null = (self.null_token.expand(batch, 1, -1), torch.ones(batch, 1, dtype=torch.bool, device=cls.device))

        messages, lengths, shares = [], [], []
        for region in range(3):
            names = [REGIONS[r] for r in range(3) if r != region] + (["asymmetry"] if self.asymmetry else [])
            parts = [groups[n] for n in names] + [null]
            memory = torch.cat([p[0] for p in parts], 1)
            valid = torch.cat([p[1] for p in parts], 1)
            lengths.append(memory.shape[1])
            query = self.projections[region](self.norms[region](cls[:, region])) + self.region_query[region]
            attended, weights = self.attention(query.unsqueeze(1), memory, memory, key_padding_mask=~valid,
                                               need_weights=record, average_attn_weights=True)
            messages.append(attended[:, 0])
            if record:
                w, start, share = weights[:, 0], 0, {}
                for n, p in zip(names + ["null"], parts):
                    share[n] = w[:, start:start+p[0].shape[1]].sum(-1)
                    start += p[0].shape[1]
                share["tract_weights"] = w      # B x memory, for tract-level interpretation
                shares.append(share)
        self.last_kv_lengths = lengths
        self.last_attention = shares if record else None
        return cls + self.output(torch.stack(messages, 1))


class ThreeRegionModel(nn.Module):
    def __init__(self, branches, mode="tract", width=64, heads=2, dropout=.1, gamma_init=.1, asymmetry=True):
        super().__init__()
        if mode not in ("none", "full_patch", "tract"):
            raise ValueError(mode)
        self.model_list = nn.ModuleList(branches)
        self.mode = mode
        dimensions = {branch.head.projection.in_features for branch in branches}
        if len(dimensions) != 1:
            raise ValueError("Final dimensions differ")
        if any(hasattr(branch.head, "dropout") for branch in branches):
            raise ValueError("Preserve the original dropout-zero classifier heads")
        dimension = dimensions.pop()
        if mode == "full_patch":
            self.cross_region = LegacyPatchCross(dimension, width, heads, dropout, gamma_init)
        elif mode == "tract":
            self.cross_region = TractCross(dimension, width, heads, dropout, asymmetry)
        else:
            self.cross_region = None
        self.device = torch.device("cpu")

    def place_branches(self, device="cuda:0"):
        # Everything on one assigned GPU (the old multi-device RNG shuffling never ran).
        self.device = torch.device(device)
        return self.to(self.device)

    def tokens(self, branch, inputs):
        captured = []
        hook = branch.norm.register_forward_hook(lambda module, args, output: captured.append(output))
        try:
            branch([x.to(self.device, non_blocking=True) for x in inputs])
        finally:
            hook.remove()
        tokens = captured[0]
        if tokens.dim() != 3 or tokens.shape[1] != 101:
            raise ValueError(tokens.shape)
        return tokens

    def forward(self, inputs, occupancy=None, details=False, record=False):
        tokens = torch.stack([self.tokens(branch, inputs[r]) for r, branch in enumerate(self.model_list)], 1)
        cls, patches = tokens[:, :, 0], tokens[:, :, 1:]
        if self.cross_region is not None:
            if occupancy is not None:
                occupancy = occupancy.to(self.device, non_blocking=True)
            cls = self.cross_region(cls, patches, occupancy, record=record)
        regional = torch.stack([branch.head.projection(cls[:, r]) for r, branch in enumerate(self.model_list)], 1)
        fused = regional.mean(1)    # raw logits in train and eval; softmax belongs to evaluation
        return (fused, regional) if details else fused


def mix_subjects(inputs, labels, alpha, probability, smoothing, rng, occupancy=None):
    """Historical Mixup (one pairing/coefficient for all nine inputs), extended to
    mix the row-normalised tract occupancy with the same coefficient."""
    coefficient = float(rng.beta(alpha, alpha)) if rng.random() < probability and alpha > 0 else 1.
    coefficient = max(coefficient, 1-coefficient)
    paired = torch.arange(len(labels)-1, -1, -1)
    targets = F.one_hot(labels, 2).float()*(1-smoothing) + smoothing/2
    targets = coefficient*targets + (1-coefficient)*targets[paired]
    if coefficient != 1.:
        inputs = [[coefficient*x + (1-coefficient)*x[paired] for x in scales] for scales in inputs]
        if occupancy is not None:
            occupancy = coefficient*occupancy + (1-coefficient)*occupancy[paired]
    return inputs, targets, coefficient, occupancy


def soft_cross_entropy(logits, targets):
    return -(targets*logits.log_softmax(-1)).sum(-1).mean()


def objective(fused, regional, targets, aux_weight):
    """Returns (total loss, fused CE, mean regional CE)."""
    main = soft_cross_entropy(fused, targets)
    auxiliary = torch.stack([soft_cross_entropy(regional[:, r], targets) for r in range(regional.shape[1])]).mean()
    return main + aux_weight*auxiliary, main, auxiliary
