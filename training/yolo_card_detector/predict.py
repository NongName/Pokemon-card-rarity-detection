"""Run the custom front-side detector on a file or a local live camera."""
from pathlib import Path
import argparse
import os
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'.ultralytics'))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,help='Image/video path, or camera number such as 0')
    parser.add_argument('--conf',type=float,default=.35)
    args=parser.parse_args()
    import torch
    from ultralytics import YOLO
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    model=YOLO(str(ROOT.parents[1]/'models'/'card_front_yolo11n.pt'))
    if args.source.isdigit():
        import cv2
        camera=cv2.VideoCapture(int(args.source))
        if not camera.isOpened():raise RuntimeError('Camera unavailable. Check macOS Camera permission and close other camera apps.')
        try:
            while True:
                ok,frame=camera.read()
                if not ok:break
                result=model.predict(frame,conf=args.conf,imgsz=640,device=device,verbose=False)[0]
                cv2.imshow('Card front detector - press Q to close',result.plot())
                if cv2.waitKey(1)&0xff==ord('q'):break
        finally:camera.release();cv2.destroyAllWindows()
    else:
        model.predict(source=args.source,conf=args.conf,imgsz=640,device=device,
            save=True,project=str(ROOT/'predictions'),name='card_front',exist_ok=True)

if __name__=='__main__':main()
