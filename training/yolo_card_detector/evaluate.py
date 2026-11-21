"""Evaluate a frozen model on held-out images; never tune on this test set."""
from pathlib import Path
import argparse
import json
import os
import time
from collections import defaultdict
ROOT = Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'.ultralytics'))
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.matplotlib'))

def iou(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return intersection/max(1e-12,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',type=Path,default=ROOT.parents[1]/'models'/'card_front_yolo11n.pt')
    args=parser.parse_args()
    import torch
    from ultralytics import YOLO
    from PIL import Image
    torch.set_num_threads(4)
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    model=YOLO(str(args.weights))
    report=ROOT/'evaluation';report.mkdir(exist_ok=True)
    metrics=model.val(data=str(ROOT/'dataset'/'data.yaml'),split='test',imgsz=640,
        batch=8,device=device,workers=0,plots=True,project=str(report),name='test',exist_ok=True)
    manifest=json.loads((ROOT/'dataset'/'manifest.json').read_text())
    samples=[r for r in manifest if r['split']=='test']
    predictions=[];totals=defaultdict(lambda:dict(tp=0,fp=0,fn=0,images=0,positive_images=0,negative_images=0,negative_false_alarms=0))
    started=time.time()
    for row in samples:
        imagepath=ROOT/'dataset'/row['image']
        result=model.predict(str(imagepath),conf=.35,imgsz=640,device=device,verbose=False)[0]
        h,w=result.orig_shape
        predicted=[dict(box=[float(v)/s for v,s in zip(box.xyxy[0].tolist(),[w,h,w,h])],confidence=float(box.conf[0])) for box in result.boxes]
        truth=[row['bbox']] if row['kind']=='front' else []
        matched=set();tp=0
        for p in sorted(predicted,key=lambda x:-x['confidence']):
            eligible=[(iou(p['box'],b),j) for j,b in enumerate(truth) if j not in matched]
            best=max(eligible,default=(0,None))
            if best[0]>=.5:matched.add(best[1]);tp+=1
        values=dict(tp=tp,fp=len(predicted)-tp,fn=len(truth)-tp,images=1,
                    positive_images=int(bool(truth)),negative_images=int(not truth),
                    negative_false_alarms=int(not truth and bool(predicted)))
        for group in ('all',row['domain']):
            for k,v in values.items():totals[group][k]+=v
        predictions.append(dict(source=row['source'],image=row['image'],domain=row['domain'],truth=truth,predictions=predicted,**values))
        if row['domain']=='handheld' or len(predictions)<=12:
            result.save(str(report/(Path(row['image']).stem+'.jpg')))
    for v in totals.values():
        v['precision']=v['tp']/max(1,v['tp']+v['fp']);v['recall']=v['tp']/max(1,v['tp']+v['fn'])
    summary=dict(test_map50=float(metrics.box.map50),test_map50_95=float(metrics.box.map),
        fixed_threshold=.35,match_iou=.5,by_domain=dict(totals),
        evaluation_seconds=time.time()-started,
        limitation='Small held-out handheld set from one person, camera and room. Not a webcam deployment accuracy claim.')
    (report/'metrics.json').write_text(json.dumps(summary,indent=2))
    (report/'predictions.json').write_text(json.dumps(predictions,indent=2))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
