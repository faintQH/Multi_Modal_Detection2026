"""Independent YOLO11s five-channel training from COCO."""
from pathlib import Path
import hashlib,yaml
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import ModelEMA
from students import source_paths,labels_for,image_array
ROOT=Path(__file__).resolve().parent
COCO=Path('weights/yolo11s.pt')
SEED=2205
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import argparse,ctypes,time,json
import torch,cv2,numpy as np
W,H,PH=640,360,384
BATCH=12
EPOCHS=24


def resize(p):
    im=image_array(p)
    assert im.shape[1]*9==im.shape[0]*16
    im=cv2.resize(im,(W,H),interpolation=cv2.INTER_LINEAR)
    ir=np.rint(im[:,:,3:6].mean(2)).astype(np.uint8)
    return np.dstack([im[:,:,:3],ir,im[:,:,6]]),labels_for(p)

def prepare(photos):
    store=torch.empty((len(photos),H,W,5),device='cuda',dtype=torch.uint8)
    gt=[]
    with ThreadPoolExecutor(max_workers=3) as ex:
        for start in range(0,len(photos),60):
            for i,(im,rows) in enumerate(ex.map(resize,photos[start:start+60]),start):
                store[i].copy_(torch.from_numpy(im))
                y=rows.astype('float32')
                y[:,2]=(y[:,2]*H+(PH-H)/2)/PH
                y[:,4]*=H/PH
                gt.append(y)
            if start%420==0: print('prepared',len(gt),flush=True)
    return store,gt

def batch(store,gt,idx,flip):
    rows=np.concatenate([np.column_stack([np.full(len(gt[j]),k),gt[j]]) for k,j in enumerate(idx)])
    x=store[torch.as_tensor(idx,device='cuda')].permute(0,3,1,2)
    if flip:
        rows[:,2]=1-rows[:,2]
        x=x.flip(3)
    x=torch.nn.functional.pad(x,(0,0,12,12),value=114).float()/255
    y=torch.as_tensor(rows,device='cuda',dtype=torch.float32)
    return dict(img=x,batch_idx=y[:,0],cls=y[:,1:2],bboxes=y[:,2:])


