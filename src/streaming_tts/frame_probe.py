"""A deliberately small text-only memorization probe with one spectrum per step."""
import math
import torch
from torch import nn
from torch.nn import functional as F

class CharacterFrames(nn.Module):
    """Encode a single string and interpolate context along a predicted frame grid.

    No trainable frame or prompt IDs. The audio head receives only local character
    context and a fractional phase within the current character interval.
    """
    def __init__(self,vocab_size, bins=513):
        super().__init__()
        self.chars=nn.Embedding(vocab_size,96)
        self.context=nn.Sequential(nn.Conv1d(96,160,5,padding=2),nn.GELU(),
                                   nn.Conv1d(160,160,5,padding=2))
        self.length=nn.Sequential(nn.Linear(160,64),nn.SiLU(),nn.Linear(64,1))
        self.head=nn.Sequential(nn.Linear(160+8,384),nn.GELU(),nn.Linear(384,384),nn.GELU(),
                                nn.Linear(384,384),nn.GELU(),nn.Linear(384,bins),nn.Softplus())

    def encode(self,ids):
        if ids.ndim!=1 or len(ids)<1:raise ValueError('Pass one nonempty text')
        ctx=self.context(self.chars(ids).T).T
        # Positive duration contributions. A single example cannot identify real word durations.
        n=F.softplus(self.length(ctx.detach())+3.).sum()
        return ctx,n

    def predict(self,ctx,frames):
        x=(torch.arange(frames,device=ctx.device)+.5)*(len(ctx)/frames)-.5
        left=x.floor().long()
        frac=(x-left).unsqueeze(1)
        a=ctx[left.clamp(0,len(ctx)-1)]
        b=ctx[(left+1).clamp(0,len(ctx)-1)]
        phase=frac*torch.arange(1,5,device=x.device)*2*math.pi
        features=torch.cat([a*(1-frac)+b*frac,phase.cos(),phase.sin()],dim=1)
        return self.head(features)/8

    @torch.no_grad()
    def generate(self,ids):
        ctx,n=self.encode(ids)
        count=int(n.round().clamp(2,2048))
        return self.predict(ctx,count)

def frame_objective(pred,target,n):
    # Predict fourth-root spectra with a positive, unbounded output.
    # The second term emphasizes strong frequency bins without clipping the target.
    x,y=pred*8,target*8
    spectrum=F.mse_loss(x,y)+.12*F.mse_loss(x.square(),y.square())
    length=(n/len(target)-1).square()
    return spectrum+length,spectrum,length
