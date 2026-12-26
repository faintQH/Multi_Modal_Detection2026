import torch
import numpy as np
from train36 import five,tilemodel,image_array
from evaluate_tiles import save_tiles
from types import SimpleNamespace
class Detector:
    def __init__(self,ep):
        self.m=tilemodel(ep).eval()
    @torch.no_grad()
    def predict(self,source,**kwargs):
        out=[]
        for j in range(0,len(source),2):
            im=np.stack([five(x) for x in source[j:j+2]])
            x=torch.from_numpy(im).cuda().permute(0,3,1,2)[:,[2,1,0,3,4]].float()/255
            assert x.shape[-2:]==(768,768)
            for pred in self.m(list(x)):
                b=SimpleNamespace(xyxy=pred['boxes'],conf=pred['scores'],cls=pred['labels']-1)
                out.append(SimpleNamespace(boxes=b))
        return out

