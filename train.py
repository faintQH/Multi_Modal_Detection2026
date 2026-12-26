"""按依赖顺序运行一个训练阶段。每个子进程仅装入一种检测架构。"""
import argparse
import subprocess
import sys
import os
from pipeline import WORK, NET, DF, setup

# 名称、输入尺寸、批量、轮数、早停耐心值
experiments = [
    ("e1_v2s_640",640,8,120,50), ("e2_v2s_960",960,4,80,40),
    ("e4_p2w_800",800,4,60,25), ("e5_rect1280",1280,4,70,25),
    ("e6_m960",960,8,55,20), ("e7_s1280",1280,6,60,20)
]
jobs={}
for name,size,batch,epochs,patience in experiments:
    key=name.split("_")[0]
    variant="m" if key=="e6" else "s"
    cfg="yolo11s-mmdv2-p2w" if key=="e4" else f"yolo11{variant}-mmdv2"
    cmd=["-m","mmd.train","--name",name,"--cfg","configs/"+cfg+".yaml",
         "--weights",f"weights/yolo11{variant}.pt","--imgsz",size,"--batch",batch,
         "--epochs",epochs,"--patience",patience,"--cache","none","--no-plots"]
    if key=="e5":cmd.extend(["--rect","--mosaic",0,"--mixup",0])
    jobs[key]=[cmd]
mix=WORK/"p4_mixup/train_mixup.py"
tile=WORK/"p20_native_tiles/train_tiles.py"
jobs.update({
    "mixup":[[mix,"prepare"],[mix,"mixup_off"]],
    "crops":[[tile,"prepare"]],
    "yolo_tile":[[tile,"train"]],
    "s640":[[WORK/"p24_dfine/fit.py"]],
    "s960":[[DF/"train24.py"]],
    "m640":[[DF/"train24.py"]],
    "m960":[[NET/"medium.py"]],
    "faster":[[NET/"faster.py"]],
    "cascade":[[NET/"cascade33.py"]],
    "swin":[[NET/"swin34.py"]],
    "swin_tile":[[NET/"train36.py"]]
})
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=[*jobs,"all"])
    parser.add_argument("--plan",action="store_true",help="只打印命令，不启动训练")
    args=parser.parse_args()
    if not args.plan:setup()
    for key in (jobs if args.stage=="all" else [args.stage]):
        os.environ["DFMODE"]="s" if key=="s960" else "m"
        for command in jobs[key]:
            line=[sys.executable,"-B",*map(str,command)]
            print(key,subprocess.list2cmdline(line),flush=True)
            if not args.plan:subprocess.run(line,check=True)

