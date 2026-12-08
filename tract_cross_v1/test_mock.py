"""CPU checks with mock backbones that expose the real MViT interface
(.norm hook -> B x 101 x D tokens, .head.projection Linear(D, 2)).

Run:  python test_mock.py   (needs torch, numpy, scikit-learn, h5py, nibabel)
"""
import copy, json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from model import ThreeRegionModel, TractCross, LegacyPatchCross, mix_subjects, objective
from occupancy_data import WithOccupancy, load_store
from common import evaluate
from tracts import TRACT_ORDER, N_TRACTS, REGION_SLICES, GRID, STRIDE, IMAGE

D = 1344
torch.manual_seed(0)


class Head(nn.Module):
    def __init__(self):
        super().__init__(); self.projection = nn.Linear(D, 2)

    def forward(self, x):
        return self.projection(x)


class MockMViT(nn.Module):
    """320/160/80 inputs -> 10x10 patch grid (stride 32 on the 320 image), C x H x W
    flattened row-major exactly like MViT's patch embedding."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(1, 8, 32, 32)
        self.lift = nn.Linear(8, D)
        self.cls = nn.Parameter(torch.randn(1, 1, D)*.02)
        self.norm = nn.LayerNorm(D)
        self.head = Head()

    def forward(self, xs):
        x = self.stem(xs[0]).flatten(2).transpose(1, 2)                 # B x 100 x 8, index = h*10 + w
        tokens = torch.cat([self.cls.expand(len(x), -1, -1), self.lift(x)], 1)
        tokens = self.norm(tokens)
        return self.head(tokens[:, 0])


def branches():
    torch.manual_seed(1)
    return [MockMViT() for _ in range(3)]


def random_occupancy(batch, absent=()):
    occ = torch.rand(batch, N_TRACTS, GRID*GRID) * (torch.rand(batch, N_TRACTS, GRID*GRID) < .1)
    occ[..., 0] += 1e-3                     # every row non-empty
    for t in absent:
        occ[:, t] = 0
    s = occ.sum(-1, keepdim=True)
    return torch.where(s > 0, occ / s.clamp_min(1e-12), occ)


def inputs(batch):
    return [[torch.randn(batch, 1, s, s) for s in (320, 160, 80)] for _ in range(3)]


results = {}

# 1. Parameter count, KV lengths and finiteness for every mode.
x, occ = inputs(4), random_occupancy(4)
for mode, kw, expected_kv in [("none", {}, None), ("full_patch", {}, [200, 200, 200]),
                              ("tract", {}, [76, 59, 59]), ("tract", {"asymmetry": False}, [51, 34, 34])]:
    m = ThreeRegionModel(branches(), mode, **kw)
    fused, regional = m(x, occ, details=True)
    assert fused.shape == (4, 2) and regional.shape == (4, 3, 2) and torch.isfinite(fused).all()
    cross = 0 if m.cross_region is None else sum(p.numel() for p in m.cross_region.parameters())
    if expected_kv: assert m.cross_region.last_kv_lengths == expected_kv
    results[f"{mode}{'' if kw.get('asymmetry', True) else '_noasym'}_cross_parameters"] = cross
assert results["full_patch_cross_parameters"] == 370497, results   # matches the documented legacy count

# 2. Zero-initialised residual: tract and legacy models start exactly at the no-interaction model.
base = ThreeRegionModel(branches(), "none").eval()
for mode in ("tract", "full_patch"):
    m = ThreeRegionModel(branches(), mode).eval()
    assert torch.equal(base(x, occ), m(x, occ)), mode
results["zero_init_equals_no_interaction"] = True

# 3. Tract tokens are the occupancy-weighted means of the region's projected patches.
m = ThreeRegionModel(branches(), "tract").eval()
cross = m.cross_region
with torch.no_grad():
    tokens = torch.stack([m.tokens(b, x[r]) for r, b in enumerate(m.model_list)], 1)
    contents, present = cross.tract_tokens(tokens[:, :, 1:], occ)
    r, t, b = 1, 6, 2       # Left region, 7th bilateral tract (CST), subject 2
    feats = cross.projections[r](cross.norms[r](tokens[b, r, 1:]))
    manual = (occ[b, REGION_SLICES[r]][t][:, None] * feats).sum(0)
    assert torch.allclose(contents[r][b, t], manual, atol=1e-5)
results["tract_token_is_weighted_patch_mean"] = True

# 4. Absent tracts are masked; even a subject with no tracts at all only reads the null token.
for absent in ([0, 10, 40], list(range(N_TRACTS))):
    o = random_occupancy(2, absent)
    f, _ = m(inputs(2), o, details=True, record=True)
    assert torch.isfinite(f).all()
    for r, share in enumerate(m.cross_region.last_attention):
        w = share["tract_weights"]
        labels = m.cross_region.memory_labels(r)
        for t in absent:
            name = TRACT_ORDER[t]
            if name in labels:
                assert float(w[:, labels.index(name)].abs().max()) == 0.
        assert torch.allclose(w.sum(-1), torch.ones(2), atol=1e-5)
    if len(absent) == N_TRACTS:
        assert all(torch.allclose(s["null"], torch.ones(2)) for s in m.cross_region.last_attention)
results["absent_tract_masking_and_null_token"] = True

# 5. Gradients: the zero-initialised output projection gets gradient at step 0; after one update
#    the attention / projection / tract embedding receive gradient as well.
m = ThreeRegionModel(branches(), "tract").train()
opt = torch.optim.SGD(m.parameters(), lr=.1)
target = torch.nn.functional.one_hot(torch.tensor([0, 1, 1, 0]), 2).float()
for step in range(2):
    opt.zero_grad()
    f, reg = m(x, occ, details=True)
    loss, _, _ = objective(f, reg, target, .3)
    loss.backward()
    c = m.cross_region
    if step == 0:
        assert c.output.weight.grad.norm() > 0
        assert c.attention.in_proj_weight.grad is None or c.attention.in_proj_weight.grad.norm() == 0
    else:
        for name in ("attention.in_proj_weight", "projections.1.weight", "tract_embedding",
                     "asymmetry_projection.weight", "region_query"):
            g = dict(c.named_parameters())[name].grad
            assert g is not None and g.norm() > 0, name
    opt.step()
results["gradient_flow"] = True

# 6. Auxiliary loss makes regional head biases identifiable: with aux_weight=0 all three
#    bias gradients are identical (only their sum matters); with aux_weight>0 they differ.
m = ThreeRegionModel(branches(), "tract")
for aux, should_equal in ((0., True), (.3, False)):
    m.zero_grad()
    f, reg = m(x, occ, details=True)
    objective(f, reg, target, aux)[0].backward()
    g = [b.head.projection.bias.grad.clone() for b in m.model_list]
    equal = torch.allclose(g[0], g[1]) and torch.allclose(g[1], g[2])
    assert equal == should_equal, (aux, g)
results["aux_loss_breaks_bias_non_identifiability"] = True

# 7. Mixup mixes occupancy with the image coefficient; the model renormalises rows.
rng = np.random.default_rng(3)
labels = torch.tensor([0, 1, 1, 0])
for _ in range(50):
    xi, tg, coef, oc = mix_subjects(x, labels, .3, 1., .05, rng, occ)
    if coef != 1.: break
assert coef != 1. and torch.allclose(oc, coef*occ + (1-coef)*occ.flip(0))
assert torch.isfinite(ThreeRegionModel(branches(), "tract")(xi, oc)).all()
results["mixup_occupancy"] = round(coef, 4)


# 8. Dataset wrapper + DataLoader collation + evaluate() with attention summaries.
class FakeTrain:
    def __init__(self, sids): self.data = np.array([[s, i % 2] for i, s in enumerate(sids)], dtype=object); self.views = 3
    def __len__(self): return len(self.data)*self.views
    def decode_index(self, i): return divmod(i, self.views)[0], None, None
    def __getitem__(self, i): s = self.decode_index(i)[0]; return [[torch.randn(1, z, z) for z in (320, 160, 80)] for _ in range(3)], int(self.data[s, 1])


class FakeVal(FakeTrain):
    def __len__(self): return len(self.data)
    def __getitem__(self, i): return [[[torch.randn(1, z, z) for z in (320, 160, 80)] for _ in range(3)]], int(self.data[i, 1])

    decode_index = property(lambda self: (_ for _ in ()).throw(AttributeError()))


sids = [f"S{i:03d}" for i in range(6)]
occ_all = random_occupancy(len(sids))
store = {s: occ_all[i] for i, s in enumerate(sids)}
train = WithOccupancy(FakeTrain(sids), store)
img, o, lab = train[7]                   # subject 2, view 1
assert torch.equal(o, store["S002"])
batch = next(iter(torch.utils.data.DataLoader(train, batch_size=5)))
assert batch[1].shape == (5, N_TRACTS, GRID*GRID)
val = WithOccupancy(FakeVal(sids), store)
assert torch.equal(val[4][1], store["S004"])
m = ThreeRegionModel(branches(), "tract")
res, *_ = evaluate(m, torch.utils.data.DataLoader(val, batch_size=2), torch.device("cpu"))
assert set(res["attention_share"]["commissural"]) == {"left", "right", "asymmetry", "null"}
shares = res["attention_share"]["left"]
assert abs(sum(shares.values()) - 1) < 1e-4, shares
results["evaluate_left_attention_share"] = {k: round(v, 3) for k, v in shares.items()}
results["evaluate_top_token_commissural"] = res["attention_top_tokens"]["commissural"][0]
res_legacy, *_ = evaluate(ThreeRegionModel(branches(), "full_patch"),
                          torch.utils.data.DataLoader(val, batch_size=2), torch.device("cpu"))
assert set(res_legacy["attention_share"]["commissural"]) == {"left", "right"}
results["evaluate_none_mode_has_no_attention"] = "attention_share" not in evaluate(
    ThreeRegionModel(branches(), "none"), torch.utils.data.DataLoader(val, batch_size=2), torch.device("cpu"))[0]

# 9. Occupancy builder on a synthetic subject: patch index must match the backbone token order.
import h5py, nibabel as nib
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)/"data"; sid = "P999"
    view = root/sid/"tractoembedding"/"da-full"; view.mkdir(parents=True)
    (root/sid/"tracts").mkdir()
    names = list(reversed(TRACT_ORDER))              # subject file order differs from global order
    rng = np.random.default_rng(0)
    n = 5000
    tract_ids = rng.integers(0, len(names), n)
    pix = rng.integers(0, IMAGE, (n, 2))
    # invert pixel_coordinates: xy = rint(e*50) + 128 (mod 320)
    embedding = ((pix - 128) / 50.).astype(np.float64)
    np.save(root/sid/"embed.npy", embedding)
    with h5py.File(root/sid/"tracts"/f"{sid}.h5", "w") as f:
        f["tract_list"] = tract_ids; f["tract_name"] = np.array([s.encode() for s in names])
    keep = np.sort(rng.choice(n, 4000, replace=False)); np.save(view/"fiber_indices.npy", keep)
    image = np.zeros((IMAGE, IMAGE, 3))
    region_of = lambda name: 0 if "comm" in name else 1 if "left" in name else 2
    for i in keep:
        image[pix[i, 0], pix[i, 1], region_of(names[tract_ids[i]])] = .5
    nib.save(nib.Nifti1Image(image, np.eye(4)), view/f"{sid}-FA1_CLR_sz{IMAGE}.nii.gz")
    csvp = Path(tmp)/"subjects.csv"; csvp.write_text("SUB_ID,DX_GROUP\nP999,1\n")
    out = Path(tmp)/"occ"
    proc = subprocess.run([sys.executable, str(Path(__file__).parent/"build_occupancy.py"), "--data-root", str(root),
                           "--subject-csv", str(csvp), "--out", str(out)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    audit = json.loads((out/"occupancy_audit.json").read_text())
    assert audit["worst_mismatch_fraction"] == 0, audit
    store = load_store(out/"occupancy.npz", audit["occupancy_sha256"])
    built = store["P999"].numpy()
    # independent recount in global order
    expect = np.zeros((N_TRACTS, GRID*GRID))
    for i in keep:
        expect[TRACT_ORDER.index(names[tract_ids[i]]), (pix[i, 0]//STRIDE)*GRID + pix[i, 1]//STRIDE] += 1
    expect = expect/np.maximum(expect.sum(1, keepdims=True), 1)
    assert np.allclose(built, expect, atol=1e-6)
    # token-order agreement: a single bright block at pixels (x in 64..95, y in 224..255) must
    # land in the token index the builder assigns, i.e. (64//32)*10 + 224//32 = 27.
    probe = MockMViT(); probe.stem.weight.data.fill_(1.); probe.stem.bias.data.zero_()
    img = torch.zeros(1, 1, IMAGE, IMAGE); img[0, 0, 64:96, 224:256] = 1.
    grid = probe.stem(img).flatten(2)[0, 0]
    assert int(grid.argmax()) == (64//STRIDE)*GRID + 224//STRIDE == 27
results["occupancy_builder_synthetic"] = "exact, 0 mismatched pixels, token order consistent"

print(json.dumps(results, indent=1))
print("ALL_CHECKS_PASSED")
