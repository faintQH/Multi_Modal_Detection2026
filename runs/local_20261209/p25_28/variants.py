import sys,types,torch,yaml
from pathlib import Path
ROOT=Path(__file__).resolve().parent
import os
BASE=ROOT.parent/'p24_dfine'
up=BASE/'up'
mode=os.environ['DFMODE']
W,H,PH=(960,540,544) if mode=='s' else (640,360,384)
pad=(PH-H)//2
ckfile=BASE/'coco.pth' if mode=='s' else ROOT/'medium.pth'
for key in ('src','src.core','src.nn','src.nn.backbone','src.misc'):
    pkg=types.ModuleType(key)
    pkg.__path__=[str(up/key.replace('.','/'))]
    sys.modules[key]=pkg
from src.core.workspace import register
sys.modules['src.core'].register=register
from src.core.workspace import GLOBAL_CONFIG
sys.modules['src.core'].GLOBAL_CONFIG=GLOBAL_CONFIG
from src.nn.backbone.hgnetv2 import HGNetv2
from src.zoo.dfine import DFINE,HybridEncoder,DFINETransformer,DFINECriterion,HungarianMatcher
def build():
    folder=up/'configs/dfine'
    d=yaml.safe_load((folder/'include/dfine_hgnetv2.yml').read_text(encoding='utf8'))
    s=yaml.safe_load((folder/f'dfine_hgnetv2_{mode}_coco.yml').read_text(encoding='utf8'))
    args=lambda k:{**d[k],**s.get(k,{})}
    m=DFINE(HGNetv2(**{**args('HGNetv2'),'pretrained':False}),HybridEncoder(**args('HybridEncoder'),eval_spatial_size=[PH,W]),DFINETransformer(**args('DFINETransformer'),num_classes=12,eval_spatial_size=[PH,W]))
    c=d['DFINECriterion']
    params=c.pop('matcher')
    params.pop('type')
    loss=DFINECriterion(matcher=HungarianMatcher(**params,use_focal_loss=True),num_classes=12,**c)
    ck=torch.load(ckfile,map_location='cpu',weights_only=True)
    w=ck['ema']['module'] if 'ema' in ck else ck.get('model',ck)
    state=m.state_dict()
    compatible={k:v for k,v in w.items() if k in state and state[k].shape==v.shape}
    print(len(compatible),m.load_state_dict(compatible,strict=False).missing_keys[:20])
    assert len(compatible)>.90*len(state)
    print(list(w)[:4])
    return m,loss
if __name__=='__main__':build()
