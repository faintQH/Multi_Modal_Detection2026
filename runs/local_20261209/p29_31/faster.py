from data29 import *
import data29 as data
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_convert
def model():
    m=fasterrcnn_resnet50_fpn_v2(weights=None,weights_backbone=None,num_classes=91,min_size=540,max_size=960,
          image_mean=[.485,.456,.406,.45,.13],image_std=[.229,.224,.225,.25,.17],box_score_thresh=.001)
    m.load_state_dict(torch.load(ROOT/'faster.pth',map_location='cpu',weights_only=True))
    c=m.backbone.body.conv1
    c.weight=torch.nn.Parameter(torch.cat([c.weight.detach(),torch.zeros_like(c.weight[:,:2])],1))
    c.in_channels=5
    m.roi_heads.box_predictor=FastRCNNPredictor(1024,13)
    return m.cuda()
def train():
    torch.manual_seed(2901)
    rng=np.random.default_rng(2901)
    m=model().train()
    for layer in m.modules():
        if isinstance(layer,torch.nn.BatchNorm2d):layer.eval()
    groups=[[],[],[]]
    for k,p in m.named_parameters():
        groups[0 if k.startswith('backbone.body') else 2 if 'box_predictor' in k else 1].append(p)
    opt=torch.optim.AdamW([dict(params=g) for g in groups],weight_decay=.0001,fused=True)
    store,gt=prepare(source_paths()['train'])
    start=time.monotonic()
    for ep in range(1,13):
        perm=rng.permutation(len(gt))
        losses=[]
        for j in range(0,len(gt),3):
            b=batch(store,gt,perm[j:j+3],rng.random()<.5)
            x=b['img'][:,[2,1,0,3,4],2:542]
            targets=[]
            for i in range(len(x)):
                sel=b['batch_idx']==i
                boxes=box_convert(b['bboxes'][sel],'cxcywh','xyxy')*x.new_tensor([960,544,960,544])
                boxes[:,1::2]-=2
                targets.append(dict(boxes=boxes,labels=b['cls'][sel,0].long()+1))
            f=min(1,((ep-1)*len(gt)+j+3)/900)*(.1+.9*np.cos(np.pi*.5*(ep-1+j/len(gt))/12)**2)
            for g,lr in zip(opt.param_groups,[.00002,.00008,.0004]):g['lr']=lr*f
            opt.zero_grad(set_to_none=True)
            loss=sum(m(list(x),targets).values())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
            if j%600==0:print(ep,j,loss.item(),time.monotonic()-start,torch.cuda.max_memory_reserved()//2**20)
        print(ep,torch.stack(losses).mean().item(),time.monotonic()-start)
        if ep%6==0:torch.save(m.state_dict(),ROOT/f'faster{ep}.pt')
if __name__=='__main__':
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    with tempfile.TemporaryFile(dir=ROOT) as data.tmp: train()
