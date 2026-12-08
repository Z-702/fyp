"""Build each subject's tract x patch occupancy for the tract-token Cross (CPU only).

For subject s and tract t, row t of the 58 x 100 matrix is the fraction of t's fibres
in the da-full input whose 320-pixel lies in final-grid patch p (p = (x//32)*10 + y//32,
the MViT token order for a C x H x W tensor built from array axes (x, y)). Absent tracts
keep an all-zero row and are masked in the model.

Pixel coordinates use exactly the formula of faithful_streamline_hotspots.pixel_coordinates,
which was verified there to reproduce the training images. Every subject is checked: the
set of pixels occupied by the selected fibres must equal the non-zero pixels of the real
FA1 sz320 image per region (mismatches are recorded; above --max-mismatch the run fails).

The da-full layout is used for all DA views: views resample fibres, but each fibre keeps
its embedding coordinate, so the tract layout over 10x10 patches is nearly unchanged.

Output: <out>/occupancy.npz with arrays  ids (S,), occupancy (S, 58, 100) float32,
fibres (S, 58) int64; plus <out>/occupancy_audit.json.
"""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np

from tracts import TRACT_ORDER, GRID, IMAGE, STRIDE, REGION_SLICES

REGION_OF = {name: r for r, sl in enumerate(REGION_SLICES) for name in TRACT_ORDER[sl]}


def pixel_coordinates(embedding, ids, size):
    xy = np.rint(embedding[ids] * (size / 6.4)).astype(np.int64) + int(size / 2 - size / 10)
    assert ((xy >= -size) & (xy < size)).all()
    return xy % size


def subject_occupancy(root, sid):
    import h5py, nibabel as nib
    # The loader also accepts new-c/{sid} and new-p/{sid} group folders.
    candidates = [root / sid, root / "new-c" / sid, root / "new-p" / sid]
    source = next((c for c in candidates if c.exists()), None)
    assert source is not None, (sid, [str(c) for c in candidates])
    view = source / "tractoembedding" / "da-full"
    embedding = np.load(source / "embed.npy", mmap_mode="r")
    with h5py.File(source / "tracts" / f"{sid}.h5", "r") as f:
        tracts_all = f["tract_list"][:].astype(np.int64)
        names = [x.decode() if isinstance(x, bytes) else str(x) for x in f["tract_name"][:]]
    assert len(embedding) == len(tracts_all)
    index_file = view / "fiber_indices.npy"
    ids = np.load(index_file).astype(np.int64) if index_file.exists() else np.arange(len(tracts_all))
    unknown = set(names) - set(TRACT_ORDER)
    assert not unknown, (sid, unknown)
    order = np.array([TRACT_ORDER.index(n) for n in names])     # subject tract id -> global row
    rows = order[tracts_all[ids]]
    regions = np.array([REGION_OF[TRACT_ORDER[k]] for k in rows])
    x, y = pixel_coordinates(embedding, ids, IMAGE).T
    patch = (x // STRIDE) * GRID + (y // STRIDE)

    counts = np.zeros((len(TRACT_ORDER), GRID*GRID), dtype=np.float64)
    np.add.at(counts, (rows, patch), 1.)
    fibres = counts.sum(1)
    occupancy = np.divide(counts, fibres[:, None], out=np.zeros_like(counts), where=fibres[:, None] > 0)

    image = np.asarray(nib.load(view / f"{sid}-FA1_CLR_sz{IMAGE}.nii.gz").get_fdata())
    assert image.shape[:2] == (IMAGE, IMAGE) and image.shape[-1] == 3, image.shape
    image = image.reshape(IMAGE, IMAGE, 3)
    check = {}
    for r in range(3):
        built = np.zeros((IMAGE, IMAGE), bool)
        built[x[regions == r], y[regions == r]] = True
        real = image[:, :, r] != 0
        check[r] = dict(built=int(built.sum()), real=int(real.sum()), mismatch=int((built ^ real).sum()))
    return occupancy.astype(np.float32), fibres.astype(np.int64), check, bool(index_file.exists())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--subject-csv", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-mismatch", type=float, default=.001,
                   help="max fraction of occupied pixels that may disagree with the FA1 image")
    a = p.parse_args()
    root, out = Path(a.data_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    sids = [r["SUB_ID"] for r in csv.DictReader(open(a.subject_csv))]
    occupancies, fibres, audit, worst = [], [], {}, 0.
    for i, sid in enumerate(sids):
        occ, n, check, indexed = subject_occupancy(root, sid)
        for c in check.values():
            worst = max(worst, c["mismatch"] / max(1, c["real"]))
        audit[sid] = dict(check=check, fiber_indices_file=indexed, absent_tracts=[TRACT_ORDER[k] for k in np.flatnonzero(n == 0)])
        occupancies.append(occ); fibres.append(n)
        print(f"{i+1}/{len(sids)} {sid} worst_mismatch_so_far={worst:.2e}", flush=True)
    np.savez_compressed(out / "occupancy.npz", ids=np.array(sids), occupancy=np.stack(occupancies), fibres=np.stack(fibres))
    digest = hashlib.sha256((out / "occupancy.npz").read_bytes()).hexdigest()
    summary = dict(subjects=len(sids), worst_mismatch_fraction=worst, tract_order=TRACT_ORDER, grid=GRID,
                   stride=STRIDE, occupancy_sha256=digest, subjects_detail=audit)
    (out / "occupancy_audit.json").write_text(json.dumps(summary, indent=1))
    if worst > a.max_mismatch:
        raise SystemExit(f"Occupancy does not reproduce the FA1 support (worst {worst:.3%}); see occupancy_audit.json")
    print("OCCUPANCY_DONE", json.dumps(dict(subjects=len(sids), worst_mismatch_fraction=worst, sha256=digest)))


if __name__ == "__main__":
    main()
