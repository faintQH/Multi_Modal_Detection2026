from swin34 import *
from train_tiles import visible_fraction,labels_to_pixels,label_path_for,read_labels,_clip_gt_boxes
SIZE=768
def five(im):
    return np.dstack([im[:,:,:3],np.rint(im[:,:,3:6].mean(2)).astype(np.uint8),im[:,:,6]])
def tilemodel(epoch=None):
    m=model()
    m.transform.min_size=(SIZE,)
    m.transform.max_size=SIZE
    path=ROOT/(f'tile36_{epoch}.pt' if epoch else 'swin12.pt')
    m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return m
def prepare36(photos):
    design=json.loads((ROOT.parent/'p20_native_tiles/design.json').read_text())
    byname={p.name:p for p in photos}
    assert len(byname)==1667 and set(byname)=={r['source'] for r in design['sources']}
    total=design['training_tiles']+design['training_whole_images']
    buf=np.memmap(data.tmp,dtype=np.uint8,mode='w+',shape=(total,SIZE,SIZE,5))
    gt=[]
    def generate(r):
        p=byname[r['source']]
        im=image_array(p)
        h,w=im.shape[:2]
        assert [h,w]==r['source_shape']
        y=_clip_gt_boxes(read_labels(label_path_for(p)))
        y=y[(y[:,3:5]>0).all(1)]
        boxes=labels_to_pixels(y,w,h)
        out=[]
        for crop in r['tiles']:
            x,t=crop['origin_xy']
            b,d,f=visible_fraction(boxes,(x,t))
            keep=(d>=2).all(1)&(f>=.20)
            assert keep.sum()==crop['boxes']
            out.append((five(im[t:t+SIZE,x:x+SIZE]),np.column_stack((y[keep,0],b[keep]))))
        if r['whole']:
            assert w*9==h*16
            arr=np.full((SIZE,SIZE,5),114,np.uint8)
            arr[168:600]=five(cv2.resize(im,(768,432)))
            out.append((arr,np.column_stack((y[:,0],boxes*(768/w)+[0,168,0,168]))))
        return out
    with ThreadPoolExecutor(max_workers=3) as ex:
        for j in range(0,1667,45):
            for out in ex.map(generate,design['sources'][j:j+45]):
                for im,y in out:
                    buf[len(gt)]=im
                    gt.append(y.astype('float32'))
            if j%360==0:print('prepared',len(gt))
    assert len(gt)==total
    print('ready',total)
    return buf,gt
def train():
    torch.manual_seed(3601)
    rng=np.random.default_rng(3601)
    m=tilemodel().train()
    for layer in m.modules():
        if isinstance(layer,torch.nn.BatchNorm2d):layer.eval()
    groups=[[],[],[]]
    for k,p in m.named_parameters():
        if p.requires_grad:groups[0 if k.startswith('backbone.body') else 2 if 'box_predictor' in k else 1].append(p)
    opt=torch.optim.AdamW([dict(params=g) for g in groups],weight_decay=.0001,fused=True)
    store,gt=prepare36(source_paths()['train'])
    start=time.monotonic()
    for ep in range(1,7):
        perm=rng.permutation(len(gt))
        losses=[]
        for j in range(0,len(gt),2):
            idx=perm[j:j+2]
            x=torch.from_numpy(store[idx]).cuda().permute(0,3,1,2)[:,[2,1,0,3,4]].float()/255
            flip=rng.random()<.5
            if flip:x=x.flip(3)
            targets=[]
            for k in idx:
                y=torch.from_numpy(gt[k]).cuda()
                boxes=y[:,1:].clone()
                if flip:boxes[:,[0,2]]=SIZE-boxes[:,[2,0]]
                targets.append(dict(boxes=boxes,labels=y[:,0].long()+1))
            f=min(1,((ep-1)*len(gt)+j+2)/650)*(.1+.9*np.cos(np.pi*.5*(ep-1+j/len(gt))/6)**2)
            for g,lr in zip(opt.param_groups,[.000006,.000025,.00005]):g['lr']=lr*f
            opt.zero_grad(set_to_none=True)
            loss=sum(m(list(x),targets).values())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
            if j%600==0:print(ep,j,loss.item(),time.monotonic()-start,torch.cuda.max_memory_reserved()//2**20)
        print(ep,torch.stack(losses).mean().item(),time.monotonic()-start)
        if ep%3==0:torch.save(m.state_dict(),ROOT/f'tile36_{ep}.pt')
if __name__=='__main__':
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    with tempfile.TemporaryFile(dir=ROOT) as data.tmp: train()
