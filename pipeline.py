"""P36 final inference. The same fusion function is used on validation and test."""
import os, sys, argparse, json, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "runs/local_20261209"
NET = WORK / "p29_31"
DF = WORK / "p25_28"
os.chdir(ROOT)
paths = [ROOT/"src", ROOT/"baseline", WORK, WORK/"p24_dfine/up"]
paths += [WORK/k for k in ("p29_31","p25_28","p24_dfine","p22_coco5","p21_fusion",
          "p20_native_tiles","p16_high_iou","p10_model_ablation","p4_mixup","submit_7model")]
sys.path[:0] = list(map(str,paths))
os.environ["PYTHONPATH"] = os.pathsep.join(map(str,paths))
for var in ("YOLO_CONFIG_DIR","MPLCONFIGDIR","TORCH_HOME","TMP","TEMP","TMPDIR","CUDA_CACHE_PATH"):
    folder=ROOT/".runtime"/var
    folder.mkdir(exist_ok=True,parents=True)
    os.environ[var]=str(folder)
os.environ.update(YOLO_OFFLINE="True",MMD_SKIP_AMP_CHECK="1",PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="2")
import numpy as np
import torch, cv2, yaml
from capture_test import test_paths, test_image, NEW_WEIGHT
from capture_proposals import source_paths, SPLIT
from evaluate_tiles import (load_view, save_view, save_tiles, fuse, write_snapshot, settings,
    collect_predictions, use_microbatches, NAMES, SCALES, RUN, prepare, scores, format_scores, group_key)
from prepare_boxes import labels_for
from mmd.submission import pack_results, audit_zip
from mmd.metrics import evaluate
from fast import enable
torch.set_num_threads(2)
cv2.setNumThreads(1)
RECIPE=[(n,k) for n in NAMES for k in SCALES if k!=640 or n=="e5_rect1280"]
EXTRA={"s960":DF/"s18.pt","m640":DF/"m18.pt","faster12":NET/"faster12.pt",
       "m960":NET/"m18.pt","cascade3":NET/"cascade3.pt","swin6":NET/"swin6.pt",
       "cascade6":NET/"cascade6.pt","faster6":NET/"faster6.pt"}
YOLO={n:NEW_WEIGHT if n=="mixup_off" else ROOT/"runs/models"/(n+".pt") for n in NAMES}
STAGES=["yolo","yolo_tile",*EXTRA,"swin_tile"]
def setup():
    work=ROOT/"data/work"
    work.mkdir(parents=True,exist_ok=True)
    SPLIT.mkdir(parents=True,exist_ok=True)
    for key in ("train","train_bal","val","train1667","val333"):
        folder=SPLIT if key in ("train1667","val333") else work
        target=folder/(key.rstrip("0123456789")+".txt")
        files=(ROOT/"splits"/(key+".txt")).read_text(encoding="utf8").splitlines()
        target.write_text("".join((ROOT/"data/raw/Train2000/visible"/n).as_posix()+"\n" for n in files),encoding="utf8")
    cfg=yaml.safe_load((ROOT/"configs/dataset.yaml").read_text(encoding="utf8"))
    cfg.update(path=(ROOT/"data/raw").as_posix(),train=(work/"train_bal.txt").as_posix(),
               val=(work/"val.txt").as_posix(),test=(ROOT/"data/raw/Test1000/visible").as_posix())
    (work/"mmd2026.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False),encoding="utf8")
    print({k:len(v) for k,v in source_paths().items()})

@torch.no_grad()
def detect(name,photos,path):
    ck=torch.load(EXTRA[name],map_location="cpu",weights_only=True)
    df=name in ("s960","m640","m960")
    if df:
        os.environ["DFMODE"]=name[0]
        if name=="m960":
            from medium import model,W,H,PH,pad
        else:
            from train24 import model,W,H,PH,pad
        m,_=model()
        m.load_state_dict(ck["model"])
        m.cuda()
    else:
        if name.startswith("cascade"):
            from cascade33 import model
        elif name=="swin6":
            from swin34 import model
        else:
            from faster import model
        m=model()
        if name.startswith("cascade"):
            m.roi_heads.stages[1:].load_state_dict(ck)
        else:
            m.load_state_dict(ck)
        W,H,PH,pad=960,540,540,0
    m.eval()
    stems=[p.stem for p in photos]
    paths={p.stem:p for p in photos}
    norm=lambda x:x
    detections={}
    for s,p in paths.items():
            raw=test_image(p)
            h,w=raw.shape[:2]
            assert w*9==h*16
            im=cv2.resize(raw,(W,H),interpolation=cv2.INTER_LINEAR)
            im=np.dstack([im[:,:,:3],np.rint(im[:,:,3:6].mean(2)).astype(np.uint8),im[:,:,6]])
            if len(detections)%200==0:print(name,len(detections),flush=True)
            x=torch.from_numpy(im).cuda().permute(2,0,1)[None].float()/255
            x=x[:,[2,1,0,3,4]]
            if not df:
                pred=m([x[0]])[0]
                rows=torch.cat([pred['boxes'],pred['scores'][:,None],pred['labels'][:,None]-1],1).cpu().numpy().astype(float)
            else:
                out=m(norm(torch.nn.functional.pad(x,(0,0,pad,pad),value=114/255)))
                conf,ids=out['pred_logits'][0].sigmoid().flatten().topk(300)
                box=out['pred_boxes'][0,ids//12]
                center=box[:,:2]
                half=box[:,2:]/2
                coords=torch.cat([center-half,center+half],1)*x.new_tensor([W,PH,W,PH])
                rows=torch.cat([coords,conf[:,None],(ids%12)[:,None]],1).cpu().numpy().astype(float)
            rows=rows[rows[:,4]>=.001][:100]
            rows[:,[0,2]]=rows[:,[0,2]].clip(0,W)*w/W
            rows[:,[1,3]]=(rows[:,[1,3]]-pad).clip(0,H)*h/H
            rows=rows[(rows[:,2]>rows[:,0])&(rows[:,3]>rows[:,1])]
            detections[s]=(rows[:,:4],rows[:,4],rows[:,5],(h,w))
    assert set(detections)==set(stems)
    save_view(detections,path)



def capture(stage,photos,cache):
    cache.mkdir(parents=True,exist_ok=True)
    target=cache/(stage+".npz")
    if stage!="yolo" and target.exists():return
    if stage in ("yolo","yolo_tile"):
        from ultralytics import YOLO as DetectorYOLO
        use_microbatches(2)
    if stage=="yolo":
        manifest=cache/"images.txt"
        manifest.write_text("".join(p.resolve().as_posix()+"\n" for p in photos),encoding="utf8")
        for name,weights in YOLO.items():
            net=None
            for n,size in RECIPE:
                path=cache/f"{n}_{size}.npz"
                if n!=name or path.exists():continue
                if net is None:net=DetectorYOLO(str(weights),task="detect")
                save_view(collect_predictions(net,str(manifest),size,settings(True)),path)
            del net
            torch.cuda.empty_cache()
    elif stage in ("swin_tile","yolo_tile"):
        if stage=="swin_tile":
            from eval36 import Detector
            net=Detector(6)
        else:
            net=DetectorYOLO(str(RUN/"weights/last.pt"),task="detect")
        save_tiles(target,net,photos,read_image=test_image)
    else:
        detect(stage,photos,target)

def merge(views,stems):
    enable()
    assert len(views)==39 and all(set(v)==set(stems) for v in views)
    preds,shapes={},{}
    for s in stems:
        shape=views[0][s][1]
        assert all(np.array_equal(v[s][1],shape) for v in views)
        parts=[v[s][0][:,:6] for i,v in enumerate(views) if i not in (31,38) or len(v[s][0])]
        preds[s]=fuse(np.concatenate(parts),shape,len(parts))
        shapes[s]=shape
    return preds,shapes

def finish(split,photos,cache,out):
    names=[f"{n}_{k}" for n,k in RECIPE]+list(EXTRA)[:2]+["yolo_tile"]+list(EXTRA)[2:]+["swin_tile"]
    stems=[p.stem for p in photos]
    preds,shapes=merge([load_view(cache/(n+".npz")) for n in names],stems)
    labels=out/"labels"
    write_snapshot(preds,labels)
    if split=="test":
        pack_results(labels,out/"results.zip",expected_stems=stems)
        info=audit_zip(out/"results.zip",expected_stems=stems)
        assert info["ok"]
    else:
        gt={p.stem:labels_for(p) for p in photos}
        ids=np.unique([group_key(s) for s in sorted(gt)],return_inverse=True)[1]
        info={area:format_scores(scores(prepare(preds,gt,shapes,ids,area))) for area in ("all","small","medium_large")}
        np.testing.assert_allclose(info["all"]["mAP50_95"],evaluate(preds,gt)["mAP50_95"],atol=1e-10)
    (out/"metrics.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    print(info)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=["setup","check","val","test"])
    parser.add_argument("--stage",choices=STAGES+["merge"])
    args=parser.parse_args()
    if args.command=="setup":setup()
    elif args.command=="check":
        from eval36 import Detector
        import ultralytics
        assert ROOT/"baseline" in Path(ultralytics.__file__).parents
        assert len(RECIPE)==29
        weights=[*YOLO.values(),*EXTRA.values(),RUN/"weights/last.pt",NET/"tile36_6.pt",
                 NET/"faster.pth",NET/"swin34.pth",DF/"medium.pth",WORK/"p24_dfine/coco.pth"]
        print("CUDA",torch.cuda.is_available(),"whole views",len(RECIPE)+len(EXTRA))
        for w in weights:print("OK" if w.exists() else "MISSING",w.relative_to(ROOT))
    else:
        split=args.command
        photos=test_paths() if split=="test" else source_paths()["val"]
        out=ROOT/"outputs"/split
        cache=out/"cache"
        if args.stage=="merge":finish(split,photos,cache,out)
        elif args.stage:capture(args.stage,photos,cache)
        else:
            for stage in STAGES+["merge"]:
                print(stage,flush=True)
                subprocess.run([sys.executable,"-B",__file__,split,"--stage",stage],check=True)

