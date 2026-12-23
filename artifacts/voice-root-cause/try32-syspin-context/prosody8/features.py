import numpy as np
def prosody(ann):
 phones=ann['phones']
 f=np.array(ann['pitch_hz'],dtype=np.float64)
 voice=np.array(ann['voicing'],dtype=np.float64)
 hop=ann['pitch_hop']
 assert f.shape==voice.shape and len(f)>0 and hop>0
 start=np.array([p['start']//hop for p in phones])
 end=np.array([(p['end']+hop-1)//hop for p in phones])
 # Divide frames like numpy.array_split. Unvoiced thirds have no pitch target.
 width=end-start
 lengths=width[:,None]//3+(np.arange(3)<(width%3)[:,None])
 offset=start[:,None]+np.cumsum(lengths,axis=1)-lengths
 j=np.arange(max(1,lengths.max()))[None,None,:]
 idx=offset[:,:,None]+j
 f[(voice<.5)|(f<=40)|~np.isfinite(f)]=np.nan
 vals=f[np.minimum(idx,len(f)-1)]
 vals[(j>=lengths[:,:,None])|(idx>=len(f))]=np.nan
 vals.sort(axis=-1)
 n=np.isfinite(vals).sum(-1)
 def element(at):return np.take_along_axis(vals,np.maximum(0,at)[...,None],-1)[...,0]
 pitch=np.log((element((n-1)//2)+element(n//2))*.5)
 energy=np.array([p['thirds'] for p in phones],dtype=np.float64)
 for i in ann.get('energy_mask',[]):
  if isinstance(i,int) and 0<=i<len(energy):energy[i]=np.nan
 raw=np.concatenate([pitch,energy],1)
 raw[~np.isfinite(raw)]=np.nan
 return raw.astype(np.float32)

def accumulate(stats,spk,features):
 for j in range(2):
  v=features[:,3*j:3*j+3].astype(np.float64)
  v=v[np.isfinite(v)]
  stats[spk,j]+=[v.size,v.sum(),v@v]

def normalize(feats,spk,stats):
 raw=stats[spk].copy()
 total=stats.sum(0)
 raw[raw[:,0]<2]=total[raw[:,0]<2]
 n,s,q=raw.T
 mean=s/n
 std=np.sqrt(np.maximum(0,q/n-mean**2))+.001
 return ((feats-mean.repeat(3))/std.repeat(3)).astype(np.float32)
