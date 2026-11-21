"""Fine-tune existing card_front detector with grouped Chaos Rising composites.
Scan identities are split BEFORE augmentation. Existing real-photo splits stay frozen.
Synthetic validation/test measure synthetic transfer only, not webcam accuracy.
"""
from pathlib import Path
import os,json,random,time,hashlib
os.environ.setdefault('YOLO_CONFIG_DIR',str(Path(__file__).resolve().parent/'.ultralytics'))
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent/'.matplotlib'))
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[2]
import datetime
OUT=ROOT/'training'/'yolo_card_detector'/('chaos-training-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S'));OUT.mkdir(exist_ok=False)
rng=np.random.default_rng(181126)
DATA=OUT/'dataset'
manifest=[]
for split in ('train','val','test'):
 for sub in ('images','labels'):
  folder=DATA/sub/split;folder.mkdir(parents=True,exist_ok=True)
  for source in (ROOT/'training/yolo_card_detector/dataset'/sub/split).glob('*'):
   if source.suffix.lower() not in ('.jpg','.jpeg','.png','.txt'):continue
   target=folder/source.name
   if not target.exists():target.symlink_to(source)
scans=sorted((ROOT/'datasets/pokemon/chaos-rising/chaos-rising').glob('*.jpg'))
assert len(scans)==122
metadata=json.loads((ROOT/'data/metadata/me4.json').read_text())
names={int(c['number']):c['name'].lower() for c in metadata}
train_names={'chespin','fletchinder','frogadier','metang','quilladin','trevenant'}
val_names={'espurr','ferrothorn'}
test_names={'deoxys','golbat'}
other_names=sorted(set(names.values())-train_names-val_names-test_names)
random.Random(42).shuffle(other_names)
val_names.update(other_names[:9]);test_names.update(other_names[9:18])
counts={'train':0,'val':0,'test':0}
for i,path in enumerate(scans):
 number=int(path.stem.split('_')[2]);name=names[number]
 split='val' if name in val_names else 'test' if name in test_names else 'train'
 counts[split]+=1
 original=cv2.imread(str(path));oh,ow=original.shape[:2]
 for j in range(3 if split=='train' else 2):
  h=w=640
  color=rng.integers(65,235,size=3)
  noise=rng.normal(0,rng.uniform(1,7),(h,w,1))
  background=np.clip(np.ones((h,w,3))*color+noise,0,255).astype(np.uint8)
  cw=rng.uniform(110,310);ch=cw*oh/ow;angle=rng.uniform(-40,40)*np.pi/180
  rect=np.float32([[-cw/2,-ch/2],[cw/2,-ch/2],[cw/2,ch/2],[-cw/2,ch/2]])
  rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
  points=rect@rot.T+rng.uniform(-.045,.045,(4,2))*cw
  lo=points.min(0);hi=points.max(0)
  center=rng.uniform(-lo+15,np.array([w,h])-hi-15)
  points=np.float32(points+center)
  H=cv2.getPerspectiveTransform(np.float32([[0,0],[ow-1,0],[ow-1,oh-1],[0,oh-1]]),points)
  card=cv2.warpPerspective(original,H,(w,h))
  mask=cv2.warpPerspective(np.full((oh,ow),255,np.uint8),H,(w,h))
  shadow=cv2.GaussianBlur(mask,(25,25),9)
  background=np.clip(background.astype(float)*(1-.22*shadow[:,:,None]/255),0,255).astype(np.uint8)
  alpha=mask[:,:,None]/255
  scene=np.clip(card*alpha+background*(1-alpha),0,255).astype(np.uint8)
  scene=np.clip(scene.astype(float)*rng.uniform(.65,1.15)+rng.uniform(-8,8),0,255).astype(np.uint8)
  if j==1:scene=cv2.GaussianBlur(scene,(3,3),rng.uniform(.3,.8))
  name=f'chaos_{path.stem}_{j}'
  cv2.imwrite(str(DATA/'images'/split/(name+'.jpg')),scene,[cv2.IMWRITE_JPEG_QUALITY,92])
  x1,y1=points.min(0);x2,y2=points.max(0)
  (DATA/'labels'/split/(name+'.txt')).write_text(f'0 {(x1+x2)/1280:.8f} {(y1+y2)/1280:.8f} {(x2-x1)/640:.8f} {(y2-y1)/640:.8f}\n')
  manifest.append(dict(source=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),split=split,image=name+'.jpg',corners=points.tolist(),annotation='Exact projected full-card corners; synthetic background'))
(OUT/'augmentation_manifest.json').write_text(json.dumps(manifest,indent=2))
(DATA/'data.yaml').write_text(f'path: "{DATA}"\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: card_front\n')
print('Prepared',len(manifest),'composites. Original splits unchanged. Chaos identities:',counts,flush=True)
import torch
from ultralytics import YOLO
torch.set_num_threads(3)
initial=ROOT/'models/card_front_yolo11n.pt'
device='mps' if torch.backends.mps.is_available() else 'cpu'
assert device=='mps','Run training with access to Apple MPS GPU'
started=time.time()
model=YOLO(str(initial))
model.train(data=str(DATA/'data.yaml'),epochs=8,imgsz=640,batch=8,device=device,workers=0,
 project=str(OUT/'runs'),name='chaos_finetune',exist_ok=False,patience=5,seed=42,
 deterministic=True,amp=False,cache=False,plots=True,save=True,optimizer='AdamW',
 lr0=.0003,lrf=.2,warmup_epochs=1,freeze=10,degrees=25,translate=.1,scale=.4,
 shear=2,perspective=.0002,fliplr=0,flipud=0,mosaic=.25,close_mosaic=2,mixup=0)
best=Path(model.trainer.save_dir)/'weights/best.pt'
metrics={}
for tag,weights in [('baseline',initial),('chaos',best)]:
 detector=YOLO(str(weights))
 metrics[tag]={}
 for split in ('val','test'):
  result=detector.val(data=str(ROOT/'training/yolo_card_detector/dataset/data.yaml'),split=split,
   imgsz=640,batch=8,device=device,workers=0,plots=True,project=str(OUT/'evaluation'),
   name=tag+'_'+split,exist_ok=True,verbose=False)
  metrics[tag][split]={k:float(v) for k,v in result.results_dict.items()}
summary=dict(initial_weights=str(initial),best=str(best),epochs_requested=8,device=device,
 training_seconds=time.time()-started,synthetic_samples=len(manifest),
 scan_identity_split=counts,handheld_identity_exclusion={'val':sorted(val_names),'test':sorted(test_names)},metrics=metrics,
 limitation='Synthetic Chaos photos are not independent real webcam performance evidence.')
(OUT/'training_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2),flush=True)
