import torch,numpy as np,time,json,ctypes,cv2
from net import ROOT,build
from coco5 import prepare,batch,source_paths,resize
from copy import deepcopy
def model():
    m,loss=build()
    stem=m.backbone.stem.stem1
    c=stem.conv
    c.weight=torch.nn.Parameter(torch.cat((c.weight.detach(),torch.zeros_like(c.weight[:,:2])),1))
    c.in_channels=5
    return m,loss
def rgb(x):
    return x[:,[2,1,0,3,4]]
def run():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(2401)
    rng=np.random.default_rng(2401)
    m,crit=model()
    m.cuda().train()
    crit.cuda()
    ema=deepcopy(m).eval().requires_grad_(False)
    groups=[[],[],[]]
    for k,p in m.named_parameters():
        if p.requires_grad: groups[0 if k.startswith('backbone') else 1 if 'score_head' in k else 2].append(p)
    opt=torch.optim.AdamW([dict(params=g) for g in groups],weight_decay=.0001,fused=True)
    rates=[.00004,.00035,.0001]
    store,gt=prepare(source_paths()['train'])
    total=18
    start=time.monotonic()
    step=0
    for ep in range(1,total+1):
        perm=rng.permutation(len(gt))
        losses=[]
        for j in range(0,len(gt),4):
            step+=1
            b=batch(store,gt,perm[j:j+4],rng.random()<.5)
            x=rgb(b['img'])
            if ep<=15:
                x[:,:3]*=torch.empty(len(x),1,1,1,device='cuda').uniform_(.8,1.2)
                x.clamp_(0,1)
            targets=[]
            for i in range(len(x)):
                use=b['batch_idx']==i
                targets.append(dict(boxes=b['bboxes'][use],labels=b['cls'][use,0].long()))
            factor=min(step/400,1)*(.1+.9*np.cos(np.pi*.5*(ep-1+j/len(gt))/total)**2)
            for g,lr in zip(opt.param_groups,rates):g['lr']=lr*factor
            opt.zero_grad(set_to_none=True)
            out=m(x,targets)
            loss=sum(crit(out,targets).values())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),.1,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                beta=min(.999,step/(step+20))
                for a,v in zip(ema.state_dict().values(),m.state_dict().values()):
                    if a.is_floating_point():a.lerp_(v,1-beta)
            losses.append(loss.detach())
            if j%400==0:print(ep,j,loss.item(),time.monotonic()-start,torch.cuda.max_memory_reserved()//2**20,flush=True)
        row=dict(epoch=ep,loss=torch.stack(losses).mean().item(),seconds=time.monotonic()-start)
        print(row,flush=True)
        with (ROOT/'history.jsonl').open('a') as f:print(json.dumps(row),file=f)
        if ep%6==0:torch.save(dict(model=ema.state_dict(),epoch=ep),ROOT/f'epoch{ep}.pt')
if __name__=='__main__':
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:run()
    finally:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
