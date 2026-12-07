"""Optimizer-update schedule; warmup is independent of expanded dataset length."""
import math

def learning_rate(update,total=1600,warmup=80,base=1e-4,start=1e-8,end=1e-6):
    if not 0<=update<total or not 0<=warmup<total-1:
        raise ValueError("Invalid schedule position")
    if update<warmup:
        return start+(base-start)*update/max(1,warmup)
    fraction=(update-warmup)/(total-1-warmup)
    return end+.5*(base-end)*(1+math.cos(math.pi*fraction))

def batch_plan(samples,total=1600,batch=20):
    updates_per_epoch=(samples+batch-1)//batch
    return [(u//updates_per_epoch,u%updates_per_epoch,
             min(batch,samples-(u%updates_per_epoch)*batch)) for u in range(total)]

