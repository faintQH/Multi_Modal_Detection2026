from data29 import *
import data29 as data
from faster import model as original
from copy import deepcopy
from torchvision.models.detection import _utils as utils
from torchvision.models.detection.roi_heads import fastrcnn_loss
from torchvision.ops import clip_boxes_to_image,box_convert

class Cascade(torch.nn.Module):
    def __init__(self,first):
        super().__init__()
        self.stages=torch.nn.ModuleList([first,deepcopy(first),deepcopy(first)])
        for i,h in enumerate(self.stages):
            h.requires_grad_(i>0)
            t=[.5,.6,.7][i]
            h.proposal_matcher=utils.Matcher(t,t,allow_low_quality_matches=False)
            h.fg_bg_sampler=utils.BalancedPositiveNegativeSampler(384,.25)
            h.box_coder=utils.BoxCoder(tuple(v*(i+1) for v in [10,10,5,5]))
            with torch.no_grad():
                for p in h.box_predictor.bbox_pred.parameters():p.mul_(i+1)

    def forward(self,features,boxes,shapes,targets=None):
        losses={}
        probs=[]
        for i,h in enumerate(self.stages):
            if self.training:
                gt=[t['boxes'] for t in targets]
                lengths=[len(b) for b in boxes]
                if i:boxes=h.add_gt_proposals(boxes,gt)
                matches,labels=h.assign_targets_to_proposals(boxes,gt,[t['labels'] for t in targets])
                idx=h.subsample(labels)
                boxes=[b[j] for b,j in zip(boxes,idx)]
                labels=[y[j] for y,j in zip(labels,idx)]
                matched=[g[m[j]] if len(g) else b for g,m,j,b in zip(gt,matches,idx,boxes)]
                reg=h.box_coder.encode(matched,boxes)
            pooled=h.box_roi_pool(features,boxes,shapes)
            logits,deltas=h.box_predictor(h.box_head(pooled))
            if self.training and i:
                cls,loc=fastrcnn_loss(logits,deltas,labels,reg)
                losses[f'cls{i}']=cls
                losses[f'loc{i}']=loc
            if not self.training:
                probs.append(logits.softmax(-1))
            if i==2:break
            with torch.no_grad():
                choice=logits[:,1:].argmax(1)+1
                if self.training:
                    y=torch.cat(labels)
                    choice=torch.where(y>0,y,choice)
                decoded=h.box_coder.decode(deltas,boxes)
                selected=decoded[torch.arange(len(choice),device=choice.device),choice]
                refined=[]
                for k,(part,b,shape) in enumerate(zip(selected.split([len(b) for b in boxes]),boxes,shapes)):
                    part=clip_boxes_to_image(part,shape)
                    valid=((part[:,2:]-part[:,:2])>.01).all(1)
                    part=torch.where(valid[:,None],part,b)
                    if self.training and i:part=part[idx[k]<lengths[k]]
                    refined.append(part)
                boxes=refined
        if self.training:return [],losses
        score=torch.stack(probs).mean(0).clamp_min(1e-12).log()
        out=h.postprocess_detections(score,deltas,boxes,shapes)
        return [dict(boxes=b,scores=s,labels=l) for b,s,l in zip(*out)],{}

def model():
    m=original()
    m.load_state_dict(torch.load(ROOT/'faster12.pt',map_location='cpu',weights_only=True))
    m.requires_grad_(False)
    m.roi_heads=Cascade(m.roi_heads)
    return m
def train():
    torch.manual_seed(3301)
    rng=np.random.default_rng(3301)
    m=model().train()
    for layer in m.modules():
        if isinstance(layer,torch.nn.BatchNorm2d):layer.eval()
    groups=[[],[]]
    for k,p in m.named_parameters():
        if p.requires_grad:groups[int('box_predictor' in k)].append(p)
    opt=torch.optim.AdamW([dict(params=g) for g in groups],weight_decay=.0001,fused=True)
    store,gt=prepare(source_paths()['train'])
    start=time.monotonic()
    for ep in range(1,7):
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
            f=min(1,((ep-1)*len(gt)+j+3)/450)*(.1+.9*np.cos(np.pi*.5*(ep-1+j/len(gt))/6)**2)
            for g,lr in zip(opt.param_groups,[.000065,.0002]):g['lr']=lr*f
            opt.zero_grad(set_to_none=True)
            loss=sum(m(list(x),targets).values())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
            if j%600==0:print(ep,j,loss.item(),time.monotonic()-start,torch.cuda.max_memory_reserved()//2**20)
        print(ep,torch.stack(losses).mean().item(),time.monotonic()-start)
        if ep%3==0:torch.save(m.roi_heads.stages[1:].state_dict(),ROOT/f'cascade{ep}.pt')
if __name__=='__main__':
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    with tempfile.TemporaryFile(dir=ROOT) as data.tmp: train()
