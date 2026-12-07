from pathlib import Path
import csv,json,hashlib,statistics,datetime
root=Path("/data05/learn2reg/tanjiaxue/fyp/result/ALS_spatial_adapter_v1_20261108_214946")
def read(p):
 with p.open() as f: rows=list(csv.DictReader(f))
 return rows
def metrics(rows,t):
 y=[int(x["label"]) for x in rows]; p=[float(x["probability_als"])>=t for x in rows]
 tp=sum(a==1 and b for a,b in zip(y,p));tn=sum(a==0 and not b for a,b in zip(y,p));fp=sum(a==0 and b for a,b in zip(y,p));fn=sum(a==1 and not b for a,b in zip(y,p))
 recall=tp/(tp+fn);spec=tn/(tn+fp)
 return dict(n=len(y),accuracy=(tp+tn)/len(y),precision=tp/(tp+fp) if tp+fp else 0,recall=recall,specificity=spec,balanced_accuracy=(recall+spec)/2,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,confusion_matrix=[[tn,fp],[fn,tp]])
def choose(rows,objective):
 u=sorted(set(float(x["probability_als"]) for x in rows))
 candidates=sorted(set([0.,.5,1.]+[(a+b)/2 for a,b in zip(u,u[1:])]))
 def key(t):
  m=metrics(rows,t)
  if objective=="balanced_accuracy":return (round(m["balanced_accuracy"],12),-abs(t-.5),t)
  return (round(m["f1"],12),round(m["specificity"],12),-abs(t-.5),t)
 return max(candidates,key=key)
def mean_metrics(items):
 keys=["accuracy","precision","recall","specificity","balanced_accuracy","f1"]
 return {k:statistics.mean(x[k] for x in items) for k in keys}
report={"experiment":str(root),"analysis":"Exploratory threshold diagnostic on previously examined outer folds; no training or checkpoint changes.","selection_rules":{"balanced_accuracy":"maximize inner balanced accuracy; ties closest to 0.5, then higher threshold","f1":"maximize inner ALS F1; ties highest specificity, then closest to 0.5, then higher threshold"},"arms":{}}
for arm in ["baseline","pool4","pool2","pool8"]:
 folds=[];outer_ids=[];all_outer=[]
 for f in range(5):
  folder=root/arm/f"fold_{f}";ip=folder/"best_inner_predictions.csv";op=folder/"outer_test_predictions.csv"
  inner=read(ip);outer=read(op)
  assert not set(x["SUB_ID"] for x in inner)&set(x["SUB_ID"] for x in outer)
  outer_ids.extend(x["SUB_ID"] for x in outer);all_outer+=outer
  saved=json.loads((folder/"outer_test_metrics.json").read_text());saved_inner=json.loads((folder/"best_inner_metrics.json").read_text())
  assert saved["selected_epoch"]==saved_inner["epoch"]
  default=metrics(outer,.5)
  assert abs(default["f1"]-saved["f1_als"])<1e-8
  result={"fold":f,"selected_epoch":saved["selected_epoch"],"outer_auc":saved["roc_auc"],"default":default,"always_als":metrics(outer,0.),"thresholds":{},"outer_probability_by_label":{},"sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [ip,op]}}
  for label in [0,1]:
   p=sorted(float(x["probability_als"]) for x in outer if int(x["label"])==label)
   result["outer_probability_by_label"][label]={"min":min(p),"median":statistics.median(p),"max":max(p)}
  for obj in ["balanced_accuracy","f1"]:
   t=choose(inner,obj)
   result["thresholds"][obj]={"threshold":t,"inner":metrics(inner,t),"outer":metrics(outer,t)}
  folds.append(result)
 assert len(outer_ids)==223 and len(set(outer_ids))==223
 summary={"default":mean_metrics([f["default"] for f in folds]),"always_als":mean_metrics([f["always_als"] for f in folds]),"auc":statistics.mean(f["outer_auc"] for f in folds)}
 for obj in ["balanced_accuracy","f1"]:summary[obj]=mean_metrics([f["thresholds"][obj]["outer"] for f in folds])
 report["arms"][arm]={"folds":folds,"fold_mean":summary}
print(json.dumps(report,ensure_ascii=False,indent=2))

