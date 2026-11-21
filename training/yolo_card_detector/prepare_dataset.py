"""Build EXIF-corrected YOLO data from reviewed annotations, keeping groups apart."""
from pathlib import Path
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
import cv2
import numpy as np
from PIL import Image, ImageOps
ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT.parents[1]/'datasets'/'card_detector_photos')
    args=parser.parse_args()
    rows=json.loads((ROOT/'annotations_reviewed.json').read_text())
    dataset=ROOT/'dataset'
    if dataset.exists():raise RuntimeError('dataset/ already exists. Use a new output folder to preserve the existing split.')
    archive=[r for r in rows if r['source'].startswith('real')]
    hand=[r for r in rows if r['source'].startswith('my card')]
    # Final corrections following full contact-sheet review.
    for i,box in {319:[.12,.09,.88,.95],409:[.07,.015,.95,.97]}.items():
        archive[i]['bbox']=box;archive[i]['annotation_method']='Manually corrected after visual review'
    updates={11:(6,58,207,252),13:(73,56,229,249),14:(30,82,205,272),
        18:(24,69,178,255),19:(30,94,207,250),21:(45,87,234,231),
        26:(47,133,127,242),27:(16,83,178,220),28:(48,66,180,240),
        30:(54,87,195,255),33:(48,60,224,291),34:(44,29,204,240),
        36:(47,115,216,237),37:(49,51,211,280)}
    for i,b in updates.items():
        hand[i]['bbox']=[max(0,min(1,(b[0]-6)/228)),b[1]/305,max(0,min(1,(b[2]-6)/228)),b[3]/305]
    (ROOT/'annotations_final.json').write_text(json.dumps(rows,indent=2))
    # Archive front/back pair IDs stay together. Union near-identical front artwork.
    def key(r):return re.sub(r'_[12]$','',Path(r['source']).stem)
    parents={key(r):key(r) for r in archive}
    def find(a):
        while parents[a]!=a:parents[a]=parents[parents[a]];a=parents[a]
        return a
    def union(a,b):parents[find(max(a,b))]=find(min(a,b))
    def phash(r):
        with Image.open(args.source/r['source']) as im:
            im=ImageOps.exif_transpose(im).convert('RGB');w,h=im.size;a,b,c,d=r['bbox']
            im=im.crop((int(a*w),int(b*h),int(c*w),int(d*h))).convert('L').resize((32,32))
            arr=cv2.dct(np.float32(im))[:8,:8].flatten()[1:]
            return arr>np.median(arr)
    positives=[r for r in archive if r['kind']=='front']
    hashes=np.array([phash(r) for r in positives]);near_pairs=[]
    for i,r in enumerate(positives):
        distances=np.sum(hashes[i+1:]!=hashes[i],axis=1)
        for j in np.flatnonzero(distances<=8)+i+1:
            union(key(r),key(positives[j]));near_pairs.append([r['source'],positives[j]['source']])
    # Hashes assign entire connected groups, independent of image order.
    def split(group):
        n=int(hashlib.sha256(('card-front-v1-seed42:'+group).encode()).hexdigest()[:8],16)%100
        return 'train' if n<70 else ('val' if n<85 else 'test')
    # Six handheld identities train, two validate, two test; all views stay together.
    handheld_groups=[(2117,2121,'trevenant','train'),(2122,2125,'golbat','test'),
        (2126,2128,'ferrothorn','val'),(2129,2132,'frogadier','train'),
        (2133,2136,'quilladin','train'),(2137,2140,'espurr','val'),
        (2141,2144,'deoxys','test'),(2145,2147,'chespin','train'),
        (2148,2150,'metang','train'),(2151,2154,'fletchinder','train')]
    for r in rows:
        if r in archive:
            r['group']='archive:'+find(key(r));r['split']=split(r['group']);r['domain']='archive'
        else:
            n=int(re.search(r'IMG_(\d+)',r['source'])[1])
            g=next(g for g in handheld_groups if g[0]<=n<=g[1]);r['group']='handheld:'+g[2];r['split']=g[3];r['domain']='handheld'
    removed=[r for r in rows if r['duplicate_of'] is not None]
    rows=[r for r in rows if r['duplicate_of'] is None]
    manifest=[];group_splits=defaultdict(set);hash_splits=defaultdict(set)
    for splitname in ('train','val','test'):
        (dataset/'images'/splitname).mkdir(parents=True);(dataset/'labels'/splitname).mkdir(parents=True)
    for i,r in enumerate(rows):
        kind=r['kind'];bbox=r['bbox'];sp=r['split'];group_splits[r['group']].add(sp);hash_splits[r['sha256_pixels']].add(sp)
        if kind=='front':
            assert bbox is not None,r
            a,b,c,d=bbox;assert 0<=a<c<=1 and 0<=b<d<=1,r
            label=f'0 {(a+c)/2:.8f} {(b+d)/2:.8f} {c-a:.8f} {d-b:.8f}\n'
        else:label=''
        name=f'{r["domain"]}_{Path(r["source"]).stem}'
        with Image.open(args.source/r['source']) as im:
            im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((1280,1280));encoded=im.copy()
        # Repeat only training handheld inputs, with independent online augmentation.
        repeats=6 if sp=='train' and r['domain']=='handheld' else 1
        for rep in range(repeats):
            stem=name+(f'_repeat{rep:02}' if rep else '')
            image_rel=f'images/{sp}/{stem}.jpg';label_rel=f'labels/{sp}/{stem}.txt'
            encoded.save(dataset/image_rel,quality=92)
            (dataset/label_rel).write_text(label)
            manifest.append(dict(**r,image=image_rel,label=label_rel,repeat=rep))
    assert all(len(v)==1 for v in group_splits.values()),'Group leakage'
    assert all(len(v)==1 for v in hash_splits.values()),'Exact image leakage'
    stats={sp:{'unique_images':sum(r['split']==sp for r in rows),
        'training_or_eval_instances':sum(r['split']==sp for r in manifest),
        'fronts':sum(r['split']==sp and r['kind']=='front' for r in rows),
        'back_negatives':sum(r['split']==sp and r['kind']=='back' for r in rows),
        'handheld_images':sum(r['split']==sp and r['domain']=='handheld' for r in rows),
        'handheld_identities':sorted(set(r['group'] for r in rows if r['split']==sp and r['domain']=='handheld'))}
        for sp in ('train','val','test')}
    stats.update(source_images=len(rows)+len(removed),unique_images=len(rows),
        removed_duplicates=[r['source'] for r in removed],near_duplicate_groups_merged=len(near_pairs),
        label_scope='Full card front, including Pokemon, Trainer and Energy cards; backs are empty-label negatives.',
        augmentation='Online train-only augmentation; handheld training images repeated six times. Validation and test are untouched.',
        limitations='Source archive backgrounds are similar. Handheld photos share one room, person and camera; splits separate card identities, not capture sessions.')
    (dataset/'data.yaml').write_text(f'path: {json.dumps(str(dataset))}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: card_front\n')
    (dataset/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (dataset/'summary.json').write_text(json.dumps(stats,indent=2))
    (dataset/'near_duplicate_pairs.json').write_text(json.dumps(near_pairs,indent=2))
    print(json.dumps(stats,indent=2),flush=True)

if __name__=='__main__':main()
