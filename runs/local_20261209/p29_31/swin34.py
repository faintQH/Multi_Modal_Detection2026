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
            h.requires_grad_(True)
            t=[.5,.6,.7][i]
            h.proposal_matcher=utils.Matcher(t,t,allow_low_quality_matches=False)
            h.fg_bg_sampler=utils.BalancedPositiveNegativeSampler(256,.25)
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
                boxes=h.add_gt_proposals(boxes,gt)
                matches,labels=h.assign_targets_to_proposals(boxes,gt,[t['labels'] for t in targets])
                idx=h.subsample(labels)
                boxes=[b[j] for b,j in zip(boxes,idx)]
                labels=[y[j] for y,j in zip(labels,idx)]
                matched=[g[m[j]] if len(g) else b for g,m,j,b in zip(gt,matches,idx,boxes)]
                reg=h.box_coder.encode(matched,boxes)
            pooled=h.box_roi_pool(features,boxes,shapes)
            logits,deltas=h.box_predictor(h.box_head(pooled))
            if self.training:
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
                    if self.training:part=part[idx[k]<lengths[k]]
                    refined.append(part)
                boxes=refined
        if self.training:return [],losses
        score=torch.stack(probs).mean(0).clamp_min(1e-12).log()
        out=h.postprocess_detections(score,deltas,boxes,shapes)
        return [dict(boxes=b,scores=s,labels=l) for b,s,l in zip(*out)],{}


from torchvision.models import swin_t
from torchvision.ops import FeaturePyramidNetwork
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool
from torchvision.models.detection import FasterRCNN
from collections import OrderedDict
import torch.nn as nn
class Backbone(nn.Module):
    out_channels=256
    def __init__(self,w):
        super().__init__()
        self.body=swin_t(weights=None).features
        self.norm=nn.ModuleList(nn.LayerNorm(96*2**i) for i in range(4))
        self.fpn=FeaturePyramidNetwork([96,192,384,768],256,extra_blocks=LastLevelMaxPool())
        for k,v in self.body.state_dict().items():
            i,rest=k.split('.',1)
            i=int(i)
            if i==0:
                key='patch_embed.'+rest.replace('0.','projection.',1).replace('2.','norm.',1)
            elif i%2:
                key=f'stages.{i//2}.blocks.'+rest.replace('attn.','attn.w_msa.').replace('mlp.0.','ffn.layers.0.0.').replace('mlp.3.','ffn.layers.1.')
            else:key=f'stages.{i//2-1}.downsample.'+rest
            p=w['backbone.'+key]
            if i and i%2==0:
                p=p.reshape(-1,p.shape[-1]//4,4)[:,:,[0,2,1,3]].transpose(1,2)
            v.copy_(p.reshape_as(v))
        c=self.body[0][0]
        c.in_channels=5
        c.weight=nn.Parameter(torch.cat([c.weight.detach(),torch.zeros_like(c.weight[:,:2])],1))
        for i in range(4):
            load(self.norm[i],w,f'backbone.norm{i}')
            load(self.fpn.inner_blocks[i][0],w,f'neck.lateral_convs.{i}.conv')
            load(self.fpn.layer_blocks[i][0],w,f'neck.fpn_convs.{i}.conv')
    def forward(self,x):
        out=OrderedDict()
        for i,layer in enumerate(self.body):
            x=layer(x)
            if i%2:out[str(i//2)]=self.norm[i//2](x).permute(0,3,1,2).contiguous()
        return self.fpn(out)
def load(layer,w,name):
    layer.load_state_dict({k:w[name+'.'+k] for k in layer.state_dict()})
def model():
    w=torch.load(ROOT/'swin34.pth',map_location='cpu',weights_only=True)['state_dict']
    m=FasterRCNN(Backbone(w),num_classes=13,min_size=540,max_size=960,
          image_mean=[.485,.456,.406,.45,.13],image_std=[.229,.224,.225,.25,.17],box_score_thresh=.001)
    for layer,name in zip((m.rpn.head.conv[0][0],m.rpn.head.cls_logits,m.rpn.head.bbox_pred),('conv','cls','reg')):
        load(layer,w,'rpn_head.rpn_'+name)
    h=m.roi_heads
    for i,layer in enumerate([h.box_head.fc6,h.box_head.fc7]):load(layer,w,'roi_head.bbox_head.shared_fcs.'+str(i))
    with torch.no_grad():
        for k,v in h.box_predictor.bbox_pred.state_dict().items():
            p=w['roi_head.bbox_head.fc_reg.'+k]
            v.copy_(p.reshape(80,4,-1).mean(0).repeat(13,1).reshape_as(v))
        nn.init.normal_(h.box_predictor.cls_score.weight,std=.01)
        nn.init.zeros_(h.box_predictor.cls_score.bias)
    m.roi_heads=Cascade(h)
    return m.cuda()
def train():
    torch.manual_seed(3401)
    rng=np.random.default_rng(3401)
    m=model().train()
    for layer in m.modules():
        if isinstance(layer,torch.nn.BatchNorm2d):layer.eval()
    groups=[[],[],[]]
    for k,p in m.named_parameters():
        if p.requires_grad:groups[0 if k.startswith('backbone.body') else 2 if 'box_predictor' in k else 1].append(p)
    opt=torch.optim.AdamW([dict(params=g) for g in groups],weight_decay=.0001,fused=True)
    store,gt=prepare(source_paths()['train'])
    start=time.monotonic()
    for ep in range(1,13):
        perm=rng.permutation(len(gt))
        losses=[]
        for j in range(0,len(gt),2):
            b=batch(store,gt,perm[j:j+2],rng.random()<.5)
            x=b['img'][:,[2,1,0,3,4],2:542]
            targets=[]
            for i in range(len(x)):
                sel=b['batch_idx']==i
                boxes=box_convert(b['bboxes'][sel],'cxcywh','xyxy')*x.new_tensor([960,544,960,544])
                boxes[:,1::2]-=2
                targets.append(dict(boxes=boxes,labels=b['cls'][sel,0].long()+1))
            f=min(1,((ep-1)*len(gt)+j+2)/1200)*(.1+.9*np.cos(np.pi*.5*(ep-1+j/len(gt))/12)**2)
            for g,lr in zip(opt.param_groups,[.000012,.00005,.0002]):g['lr']=lr*f
            opt.zero_grad(set_to_none=True)
            loss=sum(m(list(x),targets).values())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
            if j%600==0:print(ep,j,loss.item(),time.monotonic()-start,torch.cuda.max_memory_reserved()//2**20)
        print(ep,torch.stack(losses).mean().item(),time.monotonic()-start)
        if ep%6==0:torch.save(m.state_dict(),ROOT/f'swin{ep}.pt')
if __name__=='__main__':
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    with tempfile.TemporaryFile(dir=ROOT) as data.tmp: train()
