import torch as t
from pauses import *
from model import SpeechModel

def test_pauses():
    t.manual_seed(44)
    tokens=t.tensor([[1,3,1,4,1,6,1,0]])
    tags=t.tensor([punctuation("पहले, फिर। अब", tokens[0].tolist())])
    assert tags.tolist()==[[0,0,1,0,2,0,0,0]]
    assert not any(punctuation('एक', tokens[0].tolist()))
    audio=t.tensor([[240,1920,0,1440,6720,1920,480,0]])
    conf=t.ones_like(audio).float()
    net=SpeechModel(10,2).eval()
    fake=(t.tensor([[7.,7.,-5.,7.,4.,5.,6.,7.]]),t.full((1,8),math.log(28)))
    assert t.equal(audio,net.pause.apply_timing(tokens,audio*~interior(tokens),fake))
    codes=t.randint(2048,(1,7,8))
    sp=t.tensor([0])
    result=net(tokens,sp,audio,codes,scheduled=True,marks=tags,timing_info=True)
    pp=result[-2]  # The final return value is predicted pitch and energy.
    loss=pause_loss(tokens,audio,conf,pp)
    loss.backward()
    assert net.pause.net[-1].weight.grad.abs().sum(1).gt(0).all()
    assert net.pause.marks.weight.grad[1:].abs().sum(1).gt(0).all()
    assert pause_loss(tokens,audio,conf*0,pp)==0
    assert summarize(counts(tokens,audio,audio,conf))['f1']==1
    alt=tags.clone();alt[:,4]=1
    updated=net(tokens,sp,audio,codes,scheduled=True,marks=alt,timing_info=True)[-2]
    assert t.equal(pp[0][:,:4],updated[0][:,:4])
    assert pp[0][0,4]!=updated[0][0,4]
    print('Pause class, duration, punctuation, ignored gaps, edge and padding masks, causality, gradients passed')
if __name__=='__main__':
    t.set_num_threads(2)
    test_pauses()
