"""Fine-tune YOLO11n on the prepared, grouped card-front dataset."""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.ultralytics'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.matplotlib'))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--name', default='card_front_yolo11n')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    device = args.device
    if device == 'auto':
        device = 'mps' if torch.backends.mps.is_available() else (0 if torch.cuda.is_available() else 'cpu')
    print(json.dumps({'device':device, 'torch':torch.__version__, 'root':str(ROOT)}, indent=2), flush=True)
    started = time.time()
    if args.resume:
        model = YOLO(str(args.resume.resolve()))
        model.train(resume=True, device=device)
    else:
        model = YOLO(str(ROOT / 'pretrained' / 'yolo11n.pt'))
        model.train(
            data=str(ROOT/'dataset'/'data.yaml'), epochs=args.epochs,
            imgsz=args.imgsz, batch=args.batch, device=device, workers=0,
            project=str(ROOT/'runs'), name=args.name, exist_ok=False,
            patience=12, seed=42, deterministic=True, amp=False, cache=False,
            plots=True, save=True, save_period=10,
            degrees=35, translate=.15, scale=.65, shear=3, perspective=.0004,
            fliplr=0, flipud=0, mosaic=.6, close_mosaic=10, mixup=0,
        )
    run = Path(model.trainer.save_dir)
    best = run/'weights'/'best.pt'
    if not best.exists():
        raise RuntimeError(f'Training did not produce best.pt: {run}')
    (ROOT.parents[1]/'models').mkdir(exist_ok=True)
    target = ROOT.parents[1]/'models'/'card_front_yolo11n.pt'
    shutil.copy2(best,target)
    (ROOT/'requirements.lock.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    (ROOT/'training_summary.json').write_text(json.dumps({
        'model':str(target.relative_to(ROOT.parents[1])), 'run':str(run.relative_to(ROOT)),
        'initial_weights':'pretrained/yolo11n.pt', 'method':'supervised transfer learning',
        'classes':{'0':'card_front'}, 'device':str(device),
        'training_seconds':time.time()-started,
    },indent=2))
    print(f'CUSTOM MODEL SAVED: {target}',flush=True)
    subprocess.run([sys.executable,str(ROOT/'evaluate.py'),'--weights',str(target)],check=True)

if __name__ == '__main__':
    main()
