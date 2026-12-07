"""Non-adaptive SAM over the complete effective batch, with exact weight restoration."""
import torch

def sam_update(model,optimizer,inputs,targets,*,rho,micro_batch_size,device,seed,seed_fn,
               clip_norm=1.,verify_restore=False):
    if rho<0:raise ValueError("rho must be nonnegative")
    batch=len(targets)
    def backward():
        loss_sum=0.;correct=0
        for start in range(0,batch,micro_batch_size):
            end=min(start+micro_batch_size,batch)
            seed_fn(seed+start)
            micro=[[x[start:end].to(device,non_blocking=True) for x in scales] for scales in inputs]
            target=targets[start:end].to(device,non_blocking=True)
            logits=model(micro)
            loss=-(target*logits.log_softmax(-1)).sum(-1).mean()
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite SAM loss")
            (loss*((end-start)/batch)).backward()
            loss_sum+=float(loss.detach())*(end-start)
            correct+=int(logits.detach().argmax(1).eq(target.argmax(1)).sum())
        return loss_sum/batch,correct
    optimizer.zero_grad(set_to_none=True)
    first_loss,correct=backward()
    parameters=[p for p in model.parameters() if p.grad is not None]
    norm=torch.linalg.vector_norm(torch.stack([p.grad.detach().norm(2) for p in parameters]),2)
    if not torch.isfinite(norm):raise RuntimeError("Nonfinite SAM first gradient")
    backups=[]
    try:
        with torch.no_grad():
            for p in parameters:
                backups.append((p,p.detach().clone()))
                p.add_(p.grad*(rho/(norm+1e-12)))
        optimizer.zero_grad(set_to_none=True)
        second_loss,_=backward()
        second_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),clip_norm)
        if not torch.isfinite(second_norm):raise RuntimeError("Nonfinite SAM second gradient")
    finally:
        with torch.no_grad():
            for p,original in backups:p.copy_(original)
        if verify_restore:
            assert all(torch.equal(p.detach(),original) for p,original in backups)
    del backups
    optimizer.step()
    return {"first_loss":first_loss,"perturbed_loss":second_loss,"correct":correct,
            "first_gradient_norm":float(norm),"second_gradient_norm":float(second_norm),
            "rho":rho,"gradient_passes":2,"restore_verified":verify_restore}

