import torch,numpy as np,time,json,ctypes,cv2
from mnet import ROOT,BASE,mode,W,H,PH,pad,build
from students import source_paths,labels_for,image_array
from concurrent.futures import ThreadPoolExecutor
import tempfile
def resize(p):
    im=image_array(p)
    assert im.shape[1]*9==im.shape[0]*16
    im=cv2.resize(im,(W,H),interpolation=cv2.INTER_LINEAR)
    ir=np.rint(im[:,:,3:6].mean(2)).astype(np.uint8)
    return np.dstack([im[:,:,:3],ir,im[:,:,6]]),labels_for(p)

def prepare(photos):
    store=np.memmap(tmp,dtype=np.uint8,mode='w+',shape=(len(photos),H,W,5))
    gt=[]
    with ThreadPoolExecutor(max_workers=3) as ex:
        for start in range(0,len(photos),60):
            for i,(im,rows) in enumerate(ex.map(resize,photos[start:start+60]),start):
                store[i]=im
                y=rows.astype('float32')
                y[:,2]=(y[:,2]*H+(PH-H)/2)/PH
                y[:,4]*=H/PH
                gt.append(y)
            if start%420==0: print('prepared',len(gt),flush=True)
    return store,gt

def batch(store,gt,idx,flip):
    rows=np.concatenate([np.column_stack([np.full(len(gt[j]),k),gt[j]]) for k,j in enumerate(idx)])
    x=torch.from_numpy(store[idx]).cuda().permute(0,3,1,2)
    if flip:
        rows[:,2]=1-rows[:,2]
        x=x.flip(3)
    x=torch.nn.functional.pad(x,(0,0,pad,pad),value=114).float()/255
    y=torch.as_tensor(rows,device='cuda',dtype=torch.float32)
    return dict(img=x,batch_idx=y[:,0],cls=y[:,1:2],bboxes=y[:,2:])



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
    if mode=='m':
        state=torch.load(ROOT.parent/'p25_28/m18.pt',map_location='cpu',weights_only=True)['model']
        missing=m.load_state_dict({k:v for k,v in state.items() if k not in ('decoder.anchors','decoder.valid_mask')},strict=False)
        print('warm start',missing)
        assert set(missing.missing_keys)<= {'decoder.anchors','decoder.valid_mask'} and not missing.unexpected_keys
    m.cuda().train()
    crit.cuda()
    ema=deepcopy(m).eval().requires_grad_(False)
    groups=[[],[],[]]
    for k,p in m.named_parameters():
        if p.requires_grad: groups[0 if k.startswith('backbone') else 1 if 'score_head' in k else 2].append(p)
    opt=torch.optim.AdamW([dict(params=g) for g in groups],weight_decay=.0001,fused=True)
    rates=[.00002,.00008,.00006] if mode=='m' else [.00002,.00035,.0001]
    store,gt=prepare(source_paths()['train'])
    total=18
    start=time.monotonic()
    step=0
    resume=ROOT/'m12.pt'
    if resume.exists():
        ck=torch.load(resume,map_location='cpu',weights_only=True)
        assert ck['epoch']==12
        m.load_state_dict(ck['model'])
        ema.load_state_dict(ck['model'])
        print('Resume from epoch 12 EMA, fresh optimizer')
    for ep in range(1,total+1):
        perm=rng.permutation(len(gt))
        if resume.exists() and ep<=12:
            rng.random((len(gt)+3)//4)
            continue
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
        with (ROOT/f'{mode}_history.jsonl').open('a') as f:print(json.dumps(row),file=f)
        if ep%6==0:torch.save(dict(model=ema.state_dict(),epoch=ep),ROOT/f'{mode}{ep}.pt')
if __name__=='__main__':
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        with tempfile.TemporaryFile(dir=ROOT) as tmp:run()
    finally:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
