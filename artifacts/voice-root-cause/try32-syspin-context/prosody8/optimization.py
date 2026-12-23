import math,torch

def rate_at(step,total=46830):
    if step<=40:return 1e-4*step/40
    return 1e-5+4.5e-5*(1+math.cos(math.pi*(step-40)/(total-40)))

@torch.no_grad()
def update_ema(ema,student,step):
    decay=min(.999,1-1/step)
    torch._foreach_lerp_(list(ema.parameters()),list(student.parameters()),1-decay)

def masked_mse(output,targets):
    valid=torch.isfinite(targets)
    err=(output.float()-targets.nan_to_num()).square().masked_fill(~valid,0)
    return (err.sum((1,2))/valid.sum((1,2)).clamp_min(1)).mean()
