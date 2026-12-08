"""Helpers copied from consistent_fusion_fix/reference_train.py, adapted to occupancy
batches, the selectable interaction mode and attention summaries."""
import csv, hashlib, json, os, random, sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix

from model import ThreeRegionModel, TractCross, soft_cross_entropy, REGIONS


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False)); temporary.replace(path)


def append_json(path, obj):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(obj)+"\n")


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def build(cfg, spec):
    from mvit.models.mvit_model import MViT
    # Same constructor order and seed as before: backbones first, interaction after,
    # so the backbone initial fingerprint is identical across modes.
    branches = [MViT(cfg) for _ in range(3)]
    return ThreeRegionModel(branches, spec["mode"], **spec["interaction"])


def metrics(labels, probabilities):
    labels, probabilities = np.asarray(labels), np.asarray(probabilities)
    predictions = probabilities.argmax(1)
    cm = confusion_matrix(labels, predictions, labels=[0, 1])
    return {"n": len(labels), "accuracy": float(accuracy_score(labels, predictions)),
            "f1_als": float(f1_score(labels, predictions, zero_division=0)),
            "roc_auc": float(roc_auc_score(labels, probabilities[:, 1])),
            "recall_als": float(cm[1, 1]/max(1, cm[1].sum())),
            "specificity": float(cm[0, 0]/max(1, cm[0].sum())),
            "confusion_matrix": cm.tolist()}


def evaluate(model, loader, device, aux_weight=0.):
    """Fused and per-region metrics; for interaction modes also the mean attention
    share per memory group and per tract token for each querying region."""
    model.eval()
    labels_all, fused_all, regional_all = [], [], []
    loss_sum, aux_sum, seen = 0., 0., 0
    record = model.cross_region is not None
    shares, tract_weights = [dict() for _ in range(3)], [None]*3
    with torch.no_grad():
        for augmentations, occupancy, labels in loader:
            assert len(augmentations) == 1
            inputs = [[x.to(device, non_blocking=True) for x in scales] for scales in augmentations[0]]
            logits, regional = model(inputs, occupancy, details=True, record=record)
            target = torch.nn.functional.one_hot(labels.to(device), 2).to(logits.dtype)
            loss_sum += float(soft_cross_entropy(logits, target))*len(labels)
            aux_sum += float(torch.stack([soft_cross_entropy(regional[:, r], target) for r in range(3)]).mean())*len(labels)
            seen += len(labels)
            labels_all.append(labels.cpu()); fused_all.append(logits.softmax(-1).cpu())
            regional_all.append(regional.softmax(-1).cpu())
            if record:
                for r, share in enumerate(model.cross_region.last_attention):
                    for name, value in share.items():
                        if name == "tract_weights":
                            s = value.sum(0).cpu()
                            tract_weights[r] = s if tract_weights[r] is None else tract_weights[r]+s
                        else:
                            shares[r][name] = shares[r].get(name, 0.)+float(value.sum())
    labels, fused, regional = torch.cat(labels_all), torch.cat(fused_all), torch.cat(regional_all)
    result = metrics(labels, fused)
    result["validation_nll"] = loss_sum/seen
    result["validation_regional_ce"] = aux_sum/seen
    result["validation_total_objective"] = (loss_sum + aux_weight*aux_sum)/seen
    result["auxiliary_loss_weight"] = float(aux_weight)
    result["fusion_protocol"] = "mean_logits_then_single_softmax"
    result["regional"] = {name: metrics(labels, regional[:, r]) for r, name in enumerate(REGIONS)}
    if record:
        result["attention_share"] = {REGIONS[r]: {k: v/seen for k, v in shares[r].items()} for r in range(3)}
        if isinstance(model.cross_region, TractCross):
            top = {}
            for r in range(3):
                names = model.cross_region.memory_labels(r); mean = (tract_weights[r]/seen).tolist()
                top[REGIONS[r]] = sorted(zip(names, mean), key=lambda t: -t[1])[:10]
            result["attention_top_tokens"] = top
    return result, labels, fused, regional


def save_predictions(path, dataset, labels, fused, regional):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["SUB_ID", "label", "prediction", "probability_als",
                                "commissural_probability_als", "left_probability_als", "right_probability_als"])
        writer.writeheader()
        for i in range(len(labels)):
            writer.writerow({"SUB_ID": str(dataset.data[i, 0]), "label": int(labels[i]),
                             "prediction": int(fused[i].argmax()), "probability_als": float(fused[i, 1]),
                             **{name+"_probability_als": float(regional[i, r, 1]) for r, name in enumerate(REGIONS)}})


def state_fingerprint(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if name.startswith("model_list."):
            digest.update(name.encode()); digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()
