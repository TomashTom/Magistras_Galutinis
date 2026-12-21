from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
import traceback
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

EXP = Path(__file__).resolve().parent
ROOT = EXP.parent
DATA = EXP / 'data/derived/detection_v5_mixed_v1'
MANIFEST = DATA / 'source_manifest.csv'
DATA_YAML = DATA / 'data.yaml'
OUT = EXP / 'results/detection_v5_stage1_12'
LOG = EXP / 'V5_DETECTORS_STAGE1_12_LOG.txt'
EXPECTED = {'train': (5131,2266,2865), 'val': (634,282,352), 'test': (515,255,260)}
SEED = 0

# A is the original baseline. B changes image size (and batch for GPU memory).
# C changes LR only. YOLO augmentations held identical across variants.
CONFIGS = []
for architecture, filename, base_size in [
    ('YOLOv8s','yolov8s.pt',832), ('YOLO11s','yolo11s.pt',640),
    ('YOLO26s','yolo26s.pt',640)
]:
    for variant, size, batch, lr in [
        ('A',base_size,8,0.001),
        ('B',960 if architecture=='YOLOv8s' else 832,4,0.001),
        ('C',base_size,8,0.0005),
    ]:
        CONFIGS.append(dict(name=f'{architecture}_V5_{variant}', architecture=architecture,
                            variant=variant, kind='yolo', weights=filename,
                            imgsz=size, batch=batch, lr=lr))
for variant, size, lr in [('A',640,0.0025),('B',800,0.0025),('C',640,0.001)]:
    CONFIGS.append(dict(name=f'FasterRCNN_V5_{variant}',architecture='FasterRCNN',
                        variant=variant,kind='frcnn',imgsz=size,batch=1,lr=lr))

class Tee:
    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, text):
        self.stream.write(text)

        # Colorama may write during Python shutdown.
        # The log file can already be closed at that point.
        if not self.file.closed:
            self.file.write(text)
            self.file.flush()

        return len(text)

    def flush(self):
        self.stream.flush()

        if not self.file.closed:
            self.file.flush()

    def isatty(self):
        return self.stream.isatty()

    def __getattr__(self, name):
        return getattr(self.stream, name)

def stamp():
    return datetime.now().astimezone().isoformat(timespec='seconds')

def read_manifest():
    if not MANIFEST.is_file() or not DATA_YAML.is_file():
        raise FileNotFoundError(f'Missing V5 dataset files: {MANIFEST} or {DATA_YAML}')
    with MANIFEST.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 6280:
        raise ValueError(f'Expected 6280 rows, found {len(rows)}')
    seen, counts = set(), defaultdict(lambda: [0,0,0])
    for r in rows:
        sha, split, label = r['sha256'].lower().strip(), r['split'], int(r['class_id'])
        if sha in seen or split not in EXPECTED or label not in (0,1):
            raise ValueError(f'Duplicate SHA or invalid split/class: {sha}')
        seen.add(sha)
        image, bbox = Path(r['image_path']), Path(r['label_path'])
        if not image.is_file() or not bbox.is_file():
            raise FileNotFoundError(f'Missing image/label: {image} | {bbox}')
        if image.parent.name != split or bbox.parent.name != split:
            raise ValueError(f'Wrong physical split: {sha}')
        lines = [ln.strip() for ln in bbox.read_text(encoding='utf-8-sig').splitlines() if ln.strip()]
        if bool(lines) != bool(label):
            raise ValueError(f'BBox class mismatch: {sha}')
        for line in lines:
            v = list(map(float,line.split()))
            if len(v)!=5 or not all(math.isfinite(x) for x in v):
                raise ValueError(f'Invalid YOLO label: {sha}')
            cls,x,y,w,h=v
            if cls!=0 or w<=0 or h<=0 or x-w/2 < -1e-6 or y-h/2 < -1e-6 or x+w/2>1+1e-6 or y+h/2>1+1e-6:
                raise ValueError(f'Invalid YOLO BBox: {sha}')
        counts[split][0]+=1
        counts[split][1 if label else 2]+=1
    for split, expected in EXPECTED.items():
        if tuple(counts[split])!=expected:
            raise ValueError(f'Split count mismatch {split}: {counts[split]} != {expected}')
    # Freeze dataset against accidental edits between experiments (manifest hash).
    fingerprint = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    return rows, fingerprint

def weights_path(filename):
    for p in (ROOT/filename, EXP/filename):
        if p.is_file():
            return p
    raise FileNotFoundError(f'COCO pretrained weights not found locally: {filename}')

def check_environment():
    import torch, torchvision, ultralytics
    print('torch',torch.__version__, '| torchvision',torchvision.__version__,
          '| ultralytics',ultralytics.__version__)
    print('CUDA',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
    for item in CONFIGS:
        if item['kind']=='yolo':
            print('WEIGHTS',item['name'],weights_path(item['weights']))
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights
    import torch.hub
    weight = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    ckpt = Path(torch.hub.get_dir()) / 'checkpoints' / weight.url.rsplit('/',1)[-1]
    print('FasterRCNN COCO cache:',ckpt, '| exists:',ckpt.is_file())
    if not ckpt.is_file():
        print('WARNING: FasterRCNN weights may download at first training; ensure network or pre-cache.')
    if not torch.cuda.is_available():
        print('WARNING: GPU missing. --check is fine, training requires CUDA.')

def done_path(item):
    return OUT / item['name'] / '_COMPLETED.json'

def verify_done(item, fingerprint):
    path=done_path(item)
    if not path.exists(): return False
    info=json.loads(path.read_text(encoding='utf-8'))
    if info.get('manifest_sha256') != fingerprint or info.get('config')!=item:
        raise RuntimeError(f'Config/dataset changed since completed: {item["name"]}')
    if not Path(info['best_model']).is_file():
        raise RuntimeError(f'Completed marker but missing best model: {item["name"]}')
    return True

def write_done(item, best, fingerprint, metrics):
    info=dict(timestamp=stamp(),config=item,manifest_sha256=fingerprint,
              best_model=str(best),valid_metrics=metrics, test_used=False)
    p=done_path(item)
    p.write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')

def train_yolo(item, fingerprint):
    from ultralytics import YOLO
    import torch
    dest=OUT/item['name']
    best=dest/'weights/best.pt'
    last=dest/'weights/last.pt'
    kwargs=dict(data=str(DATA_YAML),imgsz=item['imgsz'],batch=item['batch'],
        epochs=120,patience=20,optimizer='AdamW',lr0=item['lr'],lrf=0.01,
        momentum=0.937,weight_decay=0.0005,warmup_epochs=3.0,
        mosaic=1.0,mixup=0.0,scale=0.5,degrees=0.0,translate=0.1,
        fliplr=0.5,flipud=0.0,hsv_h=0.015,hsv_s=0.7,hsv_v=0.4,
        seed=SEED,deterministic=True,device=0,workers=0,
        project=str(OUT),name=item['name'],exist_ok=False,plots=True,
        cache=False,amp=True,val=True,save=True)
    print('CONFIG:',json.dumps(item,ensure_ascii=False),flush=True)
    if dest.exists():
        if last.is_file():
            print('RESUME FROM:',last,flush=True)
            YOLO(str(last)).train(resume=True)
        else:
            raise RuntimeError(f'Incomplete folder with no last.pt; inspect manually: {dest}')
    else:
        YOLO(str(weights_path(item['weights']))).train(**kwargs)
    if not best.is_file() or not (dest/'results.csv').is_file():
        raise RuntimeError(f'YOLO training did not yield best model + results.csv: {dest}')
    # Use model training history: final/best validation values without touching TEST.
    with (dest/'results.csv').open(encoding='utf-8-sig',newline='') as f:
        hist=list(csv.DictReader(f))
    if not hist:
        raise RuntimeError(f'Empty YOLO history: {dest}')
    def col(row, suffix):
        hits=[k for k in row if k.strip().endswith(suffix)]
        return float(row[hits[0]]) if hits else None
    metrics=[]
    for row in hist:
        try: metrics.append((col(row,'metrics/mAP50-95(B)'),col(row,'metrics/mAP50(B)')))
        except (ValueError,TypeError): pass
    valid=[r for r in metrics if r[0] is not None and math.isfinite(r[0])]
    best_index=max(range(len(valid)),key=lambda i: valid[i][0]) if valid else None
    result=dict(best_val_map5095=valid[best_index][0] if best_index is not None else None,
                val_map50_at_best=valid[best_index][1] if best_index is not None else None,
                history_rows=len(hist))
    (dest/'v5_stage1_config.json').write_text(json.dumps(kwargs,indent=2),encoding='utf-8')
    write_done(item,best,fingerprint,result)
    print('DONE',item['name'],result,flush=True)

def frcnn_dataset_class():
    import torch
    from PIL import Image,ImageOps
    from torchvision.transforms import functional as TF
    from torch.utils.data import Dataset
    class DetectionDataset(Dataset):
        def __init__(self,rows,side,training):
            self.rows,self.side,self.training=rows,side,training
        def __len__(self): return len(self.rows)
        def __getitem__(self,index):
            r=self.rows[index]
            with Image.open(r['image_path']) as im:
                im=ImageOps.exif_transpose(im).convert('RGB')
                w,h=im.size
                scale=min(1.,self.side/max(w,h))
                if scale<1:
                    im=im.resize((max(1,round(w*scale)),max(1,round(h*scale))))
                image=TF.to_tensor(im)
            h,w=image.shape[-2:]
            bxs=[]
            for ln in Path(r['label_path']).read_text(encoding='utf-8-sig').splitlines():
                if not ln.strip(): continue
                _,x,y,bw,bh=map(float,ln.split())
                bxs.append([max(0.,(x-bw/2)*w),max(0.,(y-bh/2)*h),
                            min(float(w),(x+bw/2)*w),min(float(h),(y+bh/2)*h)])
            boxes=torch.as_tensor(bxs,dtype=torch.float32).reshape(-1,4)
            if self.training and random.random()<0.5:
                image=TF.hflip(image)
                if len(boxes):
                    x1=boxes[:,0].clone(); x2=boxes[:,2].clone()
                    boxes[:,0]=w-x2; boxes[:,2]=w-x1
            labels=torch.ones((len(boxes),),dtype=torch.int64)
            target={'boxes':boxes,'labels':labels,
                    'image_id':torch.tensor(index,dtype=torch.int64),
                    'area':(boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1]),
                    'iscrowd':torch.zeros((len(boxes),),dtype=torch.int64)}
            return image,target
    return DetectionDataset

def collate(batch): return tuple(zip(*batch))

def calc_ap(pred_records, gt_by_image, threshold):
    import numpy as np
    total_gt=sum(len(x) for x in gt_by_image.values())
    if total_gt==0: raise ValueError('No validation GT')
    used=defaultdict(set)
    tp=[]
    for score, img_id, pred_box in sorted(pred_records,key=lambda q:q[0],reverse=True):
        bxs=gt_by_image[img_id]
        best_iou, best_id=0.,-1
        for i,gt in enumerate(bxs):
            if i in used[img_id]: continue
            xa=max(gt[0],pred_box[0]); ya=max(gt[1],pred_box[1]);
            xb=min(gt[2],pred_box[2]); yb=min(gt[3],pred_box[3]);
            inter=max(0.,xb-xa)*max(0.,yb-ya)
            a=max(0.,gt[2]-gt[0])*max(0.,gt[3]-gt[1]);
            b=max(0.,pred_box[2]-pred_box[0])*max(0.,pred_box[3]-pred_box[1]);
            iou=inter/(a+b-inter) if a+b-inter>0 else 0.
            if iou>best_iou: best_iou,best_id=iou,i
        matched=int(best_id>=0 and best_iou>=threshold)
        if matched: used[img_id].add(best_id)
        tp.append(matched)
    if not tp: return 0.
    tp=np.cumsum(tp)
    fp=np.arange(1,len(tp)+1)-tp
    recall=tp/total_gt; precision=tp/np.maximum(tp+fp,1)
    # 101-point interpolated AP. Same summary type as COCO, but not official pycocotools.
    return float(np.mean([max(precision[recall>=r],default=0.) for r in np.linspace(0,1,101)]))

def validate_frcnn(model, loader, device):
    import torch
    model.eval()
    records=[]; ground_truth={}
    image_id=0
    with torch.inference_mode():
        for images,targets in loader:
            preds=model([im.to(device) for im in images])
            for pred,target in zip(preds,targets):
                ground_truth[image_id]=target['boxes'].cpu().tolist()
                for box,score,label in zip(pred['boxes'].cpu().tolist(),pred['scores'].cpu().tolist(),pred['labels'].cpu().tolist()):
                    if label==1 and score>=0.001:
                        records.append((float(score),image_id,box))
                image_id+=1
    ap=[calc_ap(records,ground_truth,round(0.5+i*0.05,2)) for i in range(10)]
    return {'ap50':ap[0], 'ap5095':sum(ap)/len(ap), 'gt_boxes':sum(map(len,ground_truth.values())), 'predictions':len(records)}

def make_frcnn(item,pretrained):
    import torchvision
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    model=torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None,
        weights_backbone=None,min_size=item['imgsz'],max_size=item['imgsz'],
        box_detections_per_img=100,box_score_thresh=0.001)
    in_features=model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor=FastRCNNPredictor(in_features,2)
    return model

def train_frcnn(item,rows,fingerprint):
    import torch
    from torch.utils.data import DataLoader
    folder=OUT/item['name']
    folder.mkdir(parents=True,exist_ok=True)
    seed=SEED; random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    Dataset=frcnn_dataset_class()
    train=[r for r in rows if r['split']=='train']
    valid=[r for r in rows if r['split']=='val']
    train_loader=DataLoader(Dataset(train,item['imgsz'],True),batch_size=1,shuffle=True,num_workers=0,
                            collate_fn=collate,pin_memory=True)
    val_loader=DataLoader(Dataset(valid,item['imgsz'],False),batch_size=1,shuffle=False,num_workers=0,
                          collate_fn=collate,pin_memory=True)
    last=folder/'last_checkpoint.pt'; best=folder/'best_model.pt'
    resume=last.exists()
    if any(folder.iterdir()) and not resume:
        raise RuntimeError(f'Existing incomplete FasterRCNN folder without checkpoint: {folder}')
    device=torch.device('cuda:0')
    model=make_frcnn(item,pretrained=not resume).to(device)
    optimizer=torch.optim.SGD(model.parameters(),lr=item['lr'],momentum=0.9,weight_decay=0.0005)
    start_epoch=1; best_ap=-1.; patience_counter=0; best_metric={}
    if resume:
        checkpoint=torch.load(last,map_location='cpu',weights_only=False)
        if checkpoint['manifest_sha256']!=fingerprint or checkpoint['config']!=item:
            raise RuntimeError('FasterRCNN checkpoint does not match config/dataset')
        model.load_state_dict(checkpoint['model']); optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch=checkpoint['epoch']+1
        best_ap=checkpoint['best_ap']; patience_counter=checkpoint['patience_counter']; best_metric=checkpoint.get('best_metric',{})
        print('RESUME FasterRCNN from epoch',start_epoch,flush=True)
    history=folder/'history.csv'
    if not history.exists():
        with history.open('w',newline='',encoding='utf-8') as f:
            csv.writer(f).writerow(['epoch','train_loss','val_AP50','val_AP50_95','minutes'])
    print('CONFIG',json.dumps(item,ensure_ascii=False),flush=True)
    for epoch in range(start_epoch,31):
        model.train(); losses=[]; start=time.monotonic()
        for step,(images,targets) in enumerate(train_loader,1):
            ims=[im.to(device,non_blocking=True) for im in images]
            tgts=[{k:v.to(device,non_blocking=True) for k,v in target.items()} for target in targets]
            optimizer.zero_grad(set_to_none=True)
            loss_dict=model(ims,tgts)
            loss=sum(loss_dict.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss: {item["name"]} epoch {epoch} step {step}')
            loss.backward(); optimizer.step()
            losses.append(loss.item())
            if step%500==0:
                print(f'{item["name"]} epoch {epoch} step {step}/{len(train_loader)} loss {losses[-1]:.5f}',flush=True)
        metric=validate_frcnn(model,val_loader,device)
        train_loss=sum(losses)/len(losses)
        minutes=(time.monotonic()-start)/60
        with history.open('a',newline='',encoding='utf-8') as f:
            csv.writer(f).writerow([epoch,train_loss,metric['ap50'],metric['ap5095'],minutes])
        print(f'{item["name"]} epoch {epoch}/30 train_loss={train_loss:.5f} VAL_AP50={metric["ap50"]:.5f} VAL_AP5095={metric["ap5095"]:.5f} minutes={minutes:.1f}',flush=True)
        if metric['ap5095']>best_ap+1e-5:
            best_ap=metric['ap5095']; best_metric=metric; patience_counter=0
            torch.save(dict(epoch=epoch,model_state_dict=model.state_dict(),config=item,
                            valid_metrics=metric,manifest_sha256=fingerprint),best)
        else:
            patience_counter+=1
        torch.save(dict(epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),
                        best_ap=best_ap,best_metric=best_metric,patience_counter=patience_counter,
                        config=item,manifest_sha256=fingerprint),last)
        if patience_counter>=8:
            print('EARLY STOPPING',item['name'], 'epoch',epoch,flush=True)
            break
    if not best.is_file(): raise RuntimeError(f'No best checkpoint for {item["name"]}')
    write_done(item,best,fingerprint,best_metric)
    print('DONE',item['name'],best_metric,flush=True)

def summarize(fingerprint):
    report=[]
    for item in CONFIGS:
        row=dict(model=item['name'],architecture=item['architecture'],variant=item['variant'],
                 imgsz=item['imgsz'],batch=item['batch'],lr=item['lr'],completed=False,
                 val_map5095='',val_map50='',weights='')
        if verify_done(item,fingerprint):
            info=json.loads(done_path(item).read_text(encoding='utf-8'))
            val=info['valid_metrics']
            row['completed']=True
            row['val_map5095']=val.get('best_val_map5095',val.get('ap5095',''))
            row['val_map50']=val.get('val_map50_at_best',val.get('ap50',''))
            row['weights']=info['best_model']
        report.append(row)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'STAGE1_12_SUMMARY.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=report[0].keys()); writer.writeheader(); writer.writerows(report)
    print('\n===== STAGE 1 SUMMARY =====')
    for r in report:
        print(r['model'], 'DONE' if r['completed'] else 'PENDING',
              'VAL mAP50-95=',r['val_map5095'],'mAP50=',r['val_map50'])
    print('Summary:',OUT/'STAGE1_12_SUMMARY.csv')
    print('NOTE: FasterRCNN AP is custom interpolated; common evaluator is needed before cross-architecture ranking.')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true',help='Only validate dataset and environment, do not train')
    args=parser.parse_args()
    print('\n'+'='*75+'\nV5 DETECTORS STAGE 1 / 12 RUNS\n'+'='*75)
    print('START',stamp())
    rows,fingerprint=read_manifest()
    print('DATASET OK: 6280 = train 5131, val 634, test 515; no exact SHA duplicates')
    print('Manifest SHA256:',fingerprint)
    check_environment()
    if args.check:
        print('CHECK SUCCESS. TRAINING NOT STARTED.')
        return
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('Training requires CUDA')
    OUT.mkdir(parents=True,exist_ok=True)
    for i,item in enumerate(CONFIGS,1):
        print('\n'+'='*75)
        print(f'[{i}/12] {item["name"]} | {stamp()}')
        print('='*75,flush=True)
        if verify_done(item,fingerprint):
            print('SKIP: already completed',flush=True)
            continue
        try:
            if item['kind']=='yolo':train_yolo(item,fingerprint)
            else:train_frcnn(item,rows,fingerprint)
        except Exception:
            print('FAILED:',item['name'],flush=True)
            traceback.print_exc()
            raise
        finally:
            if torch.cuda.is_available():torch.cuda.empty_cache()
    summarize(fingerprint)
    print('ALL 12 COMPLETED; TEST NOT EVALUATED.',stamp())

if __name__=='__main__':
    LOG.parent.mkdir(parents=True,exist_ok=True)
    with LOG.open('a',encoding='utf-8',buffering=1) as log_file:
        original_stdout,original_stderr=sys.stdout,sys.stderr
        sys.stdout=Tee(original_stdout,log_file)
        sys.stderr=Tee(original_stderr,log_file)
        try: main()
        except Exception:
            traceback.print_exc()
            print('STOPPED WITH ERROR. Re-run after fixing; completed runs will be skipped.')
            sys.exit(1)
        finally:
            sys.stdout=original_stdout;sys.stderr=original_stderr
