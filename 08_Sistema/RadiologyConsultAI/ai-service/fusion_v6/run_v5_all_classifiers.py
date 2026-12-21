# -*- coding: utf-8 -*-
"""V4 mixed data: one launcher for 10 original training methods + 12-method evaluation.
Run from original Magistras_v2 project, with its .venv Python.
Usage: python Magistras_Naujas_Nepriklausomas_Tyrimas/run_v4_all_classifiers.py
       python .../run_v4_all_classifiers.py --check
       python .../run_v4_all_classifiers.py --worker DenseNet_V3A
       python .../run_v4_all_classifiers.py --evaluate

No original source/checkpoint/test split modifications. One model per process.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import os
import subprocess
import sys
import types
from datetime import datetime
from pathlib import Path

EXP = Path(__file__).resolve().parent
ROOT = EXP.parent
SPLITS = EXP / 'data/splits/classification_v5_mixed_v2'
MODEL_ROOT = EXP / 'models/classification_v5_mixed'
OUT = EXP / 'results/classification_v5_mixed'
TRAIN_OUT = OUT / 'training'
COMPAT = OUT / 'v5_training_input'
EVAL = OUT / 'evaluation'
LOG = EXP / 'V5_ALL_EXPERIMENT_LOG.txt'
SEED = 20261003  # Preserve earlier model training seed; split seed is 20261207.

DENSE = {
    'DenseNet_V3A': ('v3a_lower_lr', 320, 8, 5e-6, 5e-5, 1e-4),
    'DenseNet_V3B': ('v3b_384', 384, 4, 1e-5, 1e-4, 1e-4),
    'DenseNet_V3C': ('v3c_weight_decay', 320, 8, 1e-5, 1e-4, 1e-3),
    'DenseNet_V3D': ('v3d_higher_lr', 320, 8, 2e-5, 2e-4, 1e-4),
    'DenseNet_V3E': ('v3e_augmentations', 320, 8, 1e-5, 1e-4, 1e-4),
    'DenseNet_V3F': ('v3f_weighted_sampling', 320, 8, 1e-5, 1e-4, 1e-4),
}
OTHER = {
    'EfficientNetV2S': ('train_efficientnetv2_s_v1.py', 'efficientnet_v2_s', 320),
    'ConvNeXtTiny': ('train_convnext_tiny_v1.py', 'convnext_tiny', 320),
    'ResNet50': ('train_resnet50_v1.py', 'resnet50', 320),
    'SwinTiny': ('train_swin_tiny_v1.py', 'swin_t', 320),
}
NAMES = list(DENSE) + list(OTHER)
PRIMARY = ['DenseNet_V3E', 'Ensemble_W3', 'DenseNet_V3B_ConvNeXt']
SPLIT_EXPECTED = {'train': 5132, 'val': 634, 'test': 515}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def check_splits():
    import csv
    import pandas as pd
    import re

    lock_path = SPLITS / "v5_training_lock.json"
    audit = json.loads(lock_path.read_text(encoding="utf-8-sig"))

    if audit["split_sizes"] != SPLIT_EXPECTED:
        raise RuntimeError("V5 split sizes changed")

    frames = {}
    required = {
        "sha256", "image_path", "class_id",
        "source", "group_id", "patient_group"
    }

    for name in ("train", "val", "test"):
        path = SPLITS / (name + ".csv")

        if digest(path) != audit["split_sha256"][name]:
            raise RuntimeError("V5 CSV changed: " + name)

        df = pd.read_csv(path, dtype=str, keep_default_na=False)

        if len(df) != SPLIT_EXPECTED[name]:
            raise RuntimeError("Wrong size: " + name)

        if not required.issubset(df.columns):
            raise RuntimeError("Missing columns: " + name)

        if df.sha256.nunique() != len(df):
            raise RuntimeError("Duplicate SHA: " + name)

        if set(df.class_id) != {"0", "1"}:
            raise RuntimeError("Invalid classes: " + name)

        if any(not Path(p).is_file() for p in df.image_path):
            raise RuntimeError("Missing image: " + name)

        frames[name] = df

    sets = {n: set(f.sha256) for n, f in frames.items()}

    for a, b in (
        ("train", "val"),
        ("train", "test"),
        ("val", "test")
    ):
        if sets[a] & sets[b]:
            raise RuntimeError("SHA overlap: " + a + "/" + b)

    if set(frames["train"].group_id) & set(frames["val"].group_id):
        raise RuntimeError("TRAIN/VAL group overlap")

    def patients(df):
        result = set()
        for row in df.itertuples(index=False):
            pg = str(row.patient_group).strip().lower()
            if pg:
                result.add(pg)

            if str(row.source).strip().lower() == "bonefract":
                for pid in re.findall(
                    r"patient\d+", str(row.image_path), re.I
                ):
                    result.add("bonefract:" + pid.lower())
        return result

    patient_sets = {
        n: patients(f) for n, f in frames.items()
    }

    for a, b in (
        ("train", "val"),
        ("train", "test"),
        ("val", "test")
    ):
        if patient_sets[a] & patient_sets[b]:
            raise RuntimeError(
                "Patient overlap: " + a + "/" + b
            )

    v4_test = (
        EXP /
        "data/splits/classification_v4_mixed_80_10_10/test.csv"
    )

    if digest(SPLITS / "test.csv") != digest(v4_test):
        raise RuntimeError("V5 TEST differs from V4 TEST")

    test212_path = (
        EXP / "data/splits/locked_test_212/locked_test_212.csv"
    )

    with test212_path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        test212 = list(csv.DictReader(f))

    if len(test212) != 212:
        raise RuntimeError("TEST212 size changed")

    protected = {
        str(r["sha256"]).strip().lower()
        for r in test212
    }

    if (sets["train"] | sets["val"]) & protected:
        raise RuntimeError("TEST212 SHA leakage")

    if sum(map(len, frames.values())) != 6281:
        raise RuntimeError("V5 total size changed")

    return frames, audit


def build_training_inputs(frames):
    """Produce V4-only compatibility CSVs; do not copy any true test into training modules."""
    import pandas as pd
    COMPAT.mkdir(parents=True, exist_ok=True)
    for key in ('train', 'val'):
        target = COMPAT / (key + '.csv')
        f = frames[key].copy()
        f['canonical_source_ref'] = f['image_path']  # Absolute Windows paths.
        f['class_label'] = f['class_id'].map({'0': 'No fracture', '1': 'Fracture'})
        f['patient_id'] = [p if p else 'UNKNOWN_SHA_' + h for p, h in zip(f.patient_group, f.sha256)]
        f['canonical_source'] = f['source']
        f['split'] = key
        # CSV contains all original V4 metadata and conventional training fields.
        if target.exists():
            old = pd.read_csv(target, dtype=str, keep_default_na=False)
            if not old.equals(f):
                raise RuntimeError(f'Existing compatibility file differs: {target}')
        else:
            f.to_csv(target, index=False, encoding='utf-8-sig')
    # Header-only technical files: ensure DenseNet old factory never loads test images.
    blank = pd.read_csv(COMPAT / 'train.csv', dtype=str, keep_default_na=False).iloc[:0]
    for name in ('technical_empty_test.csv', 'technical_empty_secondary.csv'):
        path = COMPAT / name
        if path.exists():
            if len(pd.read_csv(path)) != 0:
                raise RuntimeError(f'Technical file must be empty: {path}')
        else:
            blank.to_csv(path, index=False, encoding='utf-8-sig')
    return COMPAT / 'train.csv', COMPAT / 'val.csv'


def patch_v3e_augmentation(dataset, training):
    from torchvision import transforms
    original = dataset.get_train_transform
    def v3e():
        operations = list(original().transforms)
        if len(operations) != 5:
            raise RuntimeError('Original transform sequence changed')
        if not isinstance(operations[0], transforms.RandomHorizontalFlip):
            raise RuntimeError('Unexpected original transform #1')
        if not isinstance(operations[1], transforms.RandomRotation):
            raise RuntimeError('Unexpected original transform #2')
        operations.insert(2, transforms.RandomApply(
            [transforms.ColorJitter(brightness=0.10, contrast=0.15)], p=0.5))
        return transforms.Compose(operations)
    dataset.get_train_transform = v3e
    training.get_train_transform = v3e
    print('V3-E: preserved original + ColorJitter brightness=.10 contrast=.15 p=.5', flush=True)


def patch_v3f_sampler(dataset, training, train_path):
    import csv
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler
    yolo_file = EXP / 'data/detection_dataset_v1/split_manifest.csv'
    if not yolo_file.exists():
        raise FileNotFoundError(f'V3-F metadata is required: {yolo_file}')
    train = pd.read_csv(train_path, dtype=str, keep_default_na=False)
    yolo = pd.read_csv(yolo_file, dtype=str, keep_default_na=False)
    needed = {'sha256', 'zone', 'zone_method'}
    if not needed.issubset(yolo):
        raise RuntimeError(f'V3-F original zone annotations missing: {needed - set(yolo)}')
    if yolo.sha256.duplicated().any():
        raise RuntimeError('Duplicate YOLO SHA values')
    by_sha = yolo.set_index('sha256')
    weights = np.ones(len(train), dtype='float64')
    matched = 0
    trusted_proximal = trusted_shaft = 0
    for i, row in train.iterrows():
        sha = row['sha256']
        if sha not in by_sha.index or row['class_id'] != '1':
            continue
        matched += 1
        ann = by_sha.loc[sha]
        if ann['zone_method'] in {'V3_MANUAL', 'MENDELEY_METADATA'}:
            if ann['zone'] == 'Proximal':
                weights[i] = 2.; trusted_proximal += 1
            elif ann['zone'] == 'Shaft':
                weights[i] = 2.; trusted_shaft += 1
    positive = train.class_id.eq('1').to_numpy()
    weights[positive] /= weights[positive].mean()
    if not np.isfinite(weights).all():
        raise RuntimeError('Invalid V3-F sampler weights')
    print(f'V3-F trusted Proximal={trusted_proximal} Shaft={trusted_shaft} '
          f'annotated positives={matched}; other samples weight=1.', flush=True)
    original_create = dataset.create_dataloaders
    def v3f_create(*args, **kwargs):
        datasets, loaders = original_create(*args, **kwargs)
        observed = datasets['train'].df['sha256'].astype(str).tolist()
        if observed != train.sha256.tolist():
            raise RuntimeError('V3-F dataset/sampler ordering mismatch')
        base_loader = loaders['train']
        gen = torch.Generator().manual_seed(SEED)
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(weights, dtype=torch.double),
            num_samples=len(train), replacement=True, generator=gen)
        loaders['train'] = DataLoader(
            datasets['train'], batch_size=base_loader.batch_size,
            sampler=sampler, shuffle=False, num_workers=base_loader.num_workers,
            pin_memory=base_loader.pin_memory,
            worker_init_fn=base_loader.worker_init_fn,
            collate_fn=base_loader.collate_fn,
            drop_last=False)
        return datasets, loaders
    dataset.create_dataloaders = v3f_create
    training.create_dataloaders = v3f_create
    print('V3-F: preserved weighted replacement sampling; positive mean weight=1', flush=True)


def worker_train_dense(name):
    import torch
    from src.data import densenet_dataset as dataset
    from src.training import train_densenet161 as training
    short, size, batch, backbone_lr, head_lr, decay = DENSE[name]
    training.PROJECT_ROOT = EXP  # override below to V4-specific output root safely
    # Original trainer builds PROJECT_ROOT/models/densenet161/RUN_NAME;
    # use a unique V4 root so it cannot overwrite original experiments.
    v4root = OUT / 'dense_training_workspace'
    training.PROJECT_ROOT = v4root
    training.RUN_NAME = name
    dataset.SPLIT_DIR = COMPAT
    dataset.SPLIT_FILES = {
        'train': COMPAT / 'train.csv', 'val': COMPAT / 'val.csv',
        'test': COMPAT / 'technical_empty_test.csv',
        'secondary_evaluation': COMPAT / 'technical_empty_secondary.csv',
    }
    dataset.DATASET_ROOT = Path('.')  # absolute canonical_source_ref takes precedence
    training.SPLIT_DIR = COMPAT
    training.TRAIN_CSV = dataset.SPLIT_FILES['train']
    training.VAL_CSV = dataset.SPLIT_FILES['val']
    training.TEST_CSV = dataset.SPLIT_FILES['test']
    training.SECONDARY_CSV = dataset.SPLIT_FILES['secondary_evaluation']
    dataset.IMAGE_SIZE = size
    training.IMAGE_SIZE = size
    training.BATCH_SIZE = batch
    training.BACKBONE_LR = backbone_lr
    training.CLASSIFIER_LR = head_lr
    training.WEIGHT_DECAY = decay
    if name == 'DenseNet_V3E':
        patch_v3e_augmentation(dataset, training)
    if name == 'DenseNet_V3F':
        patch_v3f_sampler(dataset, training, COMPAT / 'train.csv')
    training.seed_everything(SEED)
    print('DenseNet:', name, 'size', size, 'batch', batch,
          'lr', backbone_lr, head_lr, 'wd', decay, flush=True)
    # Trainer reads argparse from sys.argv; do not start a smoke-test.
    sys.argv = [sys.argv[0], '--epochs', '40']
    training.main()
    # No move/copy of weights; avoid duplicating 300 MB checkpoints.


def worker_train_other(name):
    source, architecture, _ = OTHER[name]
    path = EXP / source
    src = path.read_text(encoding='utf-8-sig')
    # The four source scripts are identical in the dataset integrity guards,
    # except the model architecture. Adapt ONLY hard-coded original split lengths.
    exact = {
        'if len(train_df) != 4088:': 'if len(train_df) != 5132:',
        'if len(val_df) != 700:': 'if len(val_df) != 634:',
    }
    for old, new in exact.items():
        if src.count(old) != 1:
            raise RuntimeError(f'Original {source} has changed; expected exactly 1: {old}')
        src = src.replace(old, new, 1)

    # V4_EFFICIENTNET_BF16_STABILITY_FIX
    # FP16 numerical instability mitigation.
    # Training architecture, optimizer and LR unchanged.
    if name == 'EfficientNetV2S':
        import re
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("BF16 requires CUDA GPU")

        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("GPU does not support BF16")

        pattern = (
            r'(with torch\.autocast\(\s*'
            r'device_type=device\.type,\s*)'
            r'enabled=\(device\.type == "cuda"\)'
        )

        src, count = re.subn(
            pattern,
            r'\1enabled=(device.type == "cuda"), '
            r'dtype=torch.bfloat16',
            src
        )

        if count != 2:
            raise RuntimeError(
                f"Expected 2 autocast blocks, found {count}"
            )

        scaler_pattern = (
            r'(scaler = torch\.amp\.GradScaler\(\s*'
            r'"cuda",\s*)'
            r'enabled=\(device\.type == "cuda"\)'
        )

        src, scaler_count = re.subn(
            scaler_pattern,
            r'\1enabled=False',
            src
        )

        if scaler_count != 1:
            raise RuntimeError(
                "EfficientNet GradScaler patch failed"
            )

        print(
            "EfficientNetV2-S: BF16 enabled, "
            "GradScaler disabled; original LR preserved.",
            flush=True
        )

    module = types.ModuleType('v4_original_' + name)
    module.__file__ = str(path)
    module.__name__ = 'v4_original_' + name
    sys.modules[module.__name__] = module
    exec(compile(src, str(path), 'exec'), module.__dict__)
    # Change only data paths and V4-only results; model logic remains original.
    module.TRAIN_CSV = COMPAT / 'train.csv'
    module.VAL_CSV = COMPAT / 'val.csv'
    module.RUN_NAME = name
    module.MODEL_DIR = MODEL_ROOT / name
    module.RESULT_DIR = TRAIN_OUT / name
    if module.IMAGE_SIZE != OTHER[name][2] or module.MAX_EPOCHS != 40:
        raise RuntimeError(f'Unexpected model configuration {name}')
    print(f'Original {source}: V4 paths and fixed input counts; learning unchanged', flush=True)
    module.main()


def checkpoint(name):
    if name in DENSE:
        return OUT / 'dense_training_workspace/models/densenet161' / name / 'best_model.pt'
    return MODEL_ROOT / name / 'best_model.pt'


def training_result_dir(name):
    if name in DENSE:
        return OUT / 'dense_training_workspace/results/classification' / name
    return TRAIN_OUT / name


def completed(name):
    flag = training_result_dir(name) / '_V5_TRAIN_COMPLETED.json'
    if not flag.is_file():
        return False
    data = json.loads(flag.read_text(encoding='utf-8'))
    if data['model'] != name or data['split_train_sha'] != digest(SPLITS / 'train.csv') or data['split_val_sha'] != digest(SPLITS / 'val.csv'):
        raise RuntimeError('Completion flag invalid for ' + name)
    if not checkpoint(name).is_file():
        raise RuntimeError('Checkpoint missing for ' + name)
    return True


def worker(name):
    frames, _ = check_splits()
    build_training_inputs(frames)
    if completed(name):
        print(f'{name} already completed, skipping', flush=True)
        return
    target = checkpoint(name)
    result_dir = training_result_dir(name)
    if target.exists() or result_dir.exists():
        raise RuntimeError(f'{name}: partial training exists. Not silently restarting/overwriting: {result_dir}')
    if name in DENSE:
        worker_train_dense(name)
    else:
        worker_train_other(name)
    if not target.is_file() or not (result_dir / 'training_history.csv').is_file():
        raise RuntimeError(f'{name}: best checkpoint or training history missing')
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / '_V5_TRAIN_COMPLETED.json').write_text(json.dumps({
        'model': name, 'finished_utc': datetime.utcnow().isoformat() + 'Z',
        'split_train_sha': digest(SPLITS / 'train.csv'),
        'split_val_sha': digest(SPLITS / 'val.csv'),
        'checkpoint_sha256': digest(target),
    }, indent=2), encoding='utf-8')
    print(f'{name}: TRAIN COMPLETE', flush=True)


def build_architecture(name):
    from torch import nn
    from torchvision import models
    if name in DENSE:
        model = models.densenet161(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, 1)
    elif name == 'EfficientNetV2S':
        model = models.efficientnet_v2_s(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    elif name == 'ConvNeXtTiny':
        model = models.convnext_tiny(weights=None)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, 1)
    elif name == 'ResNet50':
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 1)
    elif name == 'SwinTiny':
        model = models.swin_t(weights=None)
        model.head = nn.Linear(model.head.in_features, 1)
    else:
        raise ValueError(name)
    return model


def predict_all(name, frame, device):
    import numpy as np
    import torch
    from torch.utils.data import Dataset, DataLoader
    from PIL import Image
    from src.data import densenet_dataset
    class TestSet(Dataset):
        def __init__(self, src, transform):
            self.frame = src.reset_index(drop=True)
            self.transform = transform
        def __len__(self):
            return len(self.frame)
        def __getitem__(self, i):
            with Image.open(self.frame.iloc[i]['image_path']) as im:
                return self.transform(im.convert('RGB'))
    ck = torch.load(checkpoint(name), map_location='cpu', weights_only=True)
    model = build_architecture(name)
    model.load_state_dict(ck['model_state_dict'], strict=True)
    size = int(ck.get('image_size', DENSE[name][1] if name in DENSE else OTHER[name][2]))
    densenet_dataset.IMAGE_SIZE = size
    data = TestSet(frame, densenet_dataset.get_eval_transform())
    loader = DataLoader(data, batch_size=(2 if name == 'SwinTiny' else 4), shuffle=False,
                        num_workers=0, pin_memory=device.type == 'cuda')
    model = model.to(device).eval()
    out = []
    with torch.inference_mode():
        for images in loader:
            images = images.to(device, non_blocking=True)
            if name in DENSE and device.type == 'cuda':
                # Preserve earlier DenseNet VALID AMP evaluation methodology.
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    logits = model(images).flatten()
            else:
                logits = model(images).flatten()
            out.extend(torch.sigmoid(logits.float()).cpu().numpy().tolist())
    del model, data, loader, ck
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    if len(out) != len(frame):
        raise RuntimeError(f'{name} prediction count mismatch')
    return np.asarray(out, dtype='float64')


def metrics(y, p, threshold=0.5):
    import numpy as np
    from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                                 roc_auc_score, average_precision_score, confusion_matrix, precision_recall_curve, auc)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    pr_precision, pr_recall, _ = precision_recall_curve(y, p)
    return dict(threshold=threshold, accuracy=float(accuracy_score(y, pred)),
                sensitivity=float(recall_score(y, pred)), specificity=float(tn/(tn+fp)),
                precision=float(precision_score(y, pred, zero_division=0)),
                f1=float(f1_score(y, pred, zero_division=0)),
                roc_auc=float(roc_auc_score(y, p)),
                pr_auc=float(auc(pr_recall, pr_precision)),
                average_precision=float(average_precision_score(y, p)),
                tp=int(tp), tn=int(tn), fp=int(fp), fn=int(fn))


def evaluate():
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
    import torch
    frames, _ = check_splits()
    for name in NAMES:
        if not completed(name):
            raise RuntimeError(f'{name} has not completed training; TEST remains locked')
    EVAL.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    all_metrics = []
    predictions = {}
    for split in ('val', 'test'):
        frame = frames[split]
        y = frame.class_id.astype(int).to_numpy()
        pred_path = EVAL / (split + '_all_probabilities.csv')
        if pred_path.exists():
            pred = pd.read_csv(pred_path, dtype=str, keep_default_na=False)
            if list(pred.sha256) != list(frame.sha256) or len(pred) != len(frame):
                raise RuntimeError(f'Existing {split} predictions do not match frozen split')
            probs = {name: pred[name].astype(float).to_numpy() for name in NAMES}
        else:
            probs = {}
            for i, name in enumerate(NAMES, 1):
                print(f'[{split.upper()}] Model {i}/10 {name}', flush=True)
                probs[name] = predict_all(name, frame, device)
            pred = pd.DataFrame({'sha256': frame.sha256, 'class_id': frame.class_id})
            for name in NAMES:
                pred[name] = probs[name]
            pred.to_csv(pred_path, index=False, float_format='%.10g')
        # Original W3 and prior selected 0.3/0.7 pair: do not tune on test.
        probs['Ensemble_W3'] = .4*probs['DenseNet_V3C'] + .3*probs['EfficientNetV2S'] + .3*probs['ConvNeXtTiny']
        probs['DenseNet_V3B_ConvNeXt'] = .3*probs['DenseNet_V3B'] + .7*probs['ConvNeXtTiny']
        predictions[split] = probs
        for name, p in probs.items():
            th = 0.2292 if name == 'DenseNet_V3B_ConvNeXt' else 0.5
            row = {'split': split, 'model': name, **metrics(y, p, th)}
            all_metrics.append(row)
    res = pd.DataFrame(all_metrics)
    res.to_csv(EVAL / 'V4_all_12_metrics_VALID_TEST.csv', index=False)
    print('\nV4 FINAL METRICS:')
    print(res[['split', 'model', 'accuracy', 'sensitivity', 'specificity', 'f1', 'roc_auc', 'pr_auc']].round(4).to_string(index=False), flush=True)
    y = frames['test'].class_id.astype(int).to_numpy()
    ps = predictions['test']
    for kind in ('ROC', 'PR'):
        fig, ax = plt.subplots(figsize=(8, 6))
        for name in PRIMARY:
            if kind == 'ROC':
                xx, yy, _ = roc_curve(y, ps[name])
                score = metrics(y, ps[name])['roc_auc']
                ax.set(xlabel='False positive rate', ylabel='True positive rate')
            else:
                yy, xx, _ = precision_recall_curve(y, ps[name])
                score = metrics(y, ps[name])['pr_auc']
                ax.set(xlabel='Recall', ylabel='Precision')
            ax.plot(xx, yy, label=f'{name} ({score:.3f})')
        ax.legend(fontsize=8); ax.grid(alpha=.25)
        ax.set_title('V4 mixed TEST-515: ' + kind)
        fig.tight_layout(); fig.savefig(EVAL / f'V4_TEST_{kind}_primary.png', dpi=300)
        plt.close(fig)
    for name in PRIMARY:
        th = 0.2292 if name == 'DenseNet_V3B_ConvNeXt' else 0.5
        cm = confusion_matrix(y, (ps[name] >= th).astype(int), labels=[0, 1])
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.imshow(cm, cmap='Blues')
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=15)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=['No fracture', 'Fracture'],
               yticklabels=['No fracture', 'Fracture'], xlabel='Predicted', ylabel='Actual', title=name)
        fig.tight_layout(); fig.savefig(EVAL / ('V4_CM_' + name + '.png'), dpi=300)
        plt.close(fig)
    (EVAL / 'V4_evaluation_info.json').write_text(json.dumps({
        'experiment': 'V4_mixed_80_10_10',
        'split_sha256': {s: digest(SPLITS / (s + '.csv')) for s in SPLIT_EXPECTED},
        'test_n': 515, 'test_status': 'internal_repartitioned_not_new_external_holdout',
        'earlier_v3_exposure': True,
        'thresholds': {'individual': 0.5, 'W3': 0.5, 'DenseNet_V3B_ConvNeXt': 0.2292},
        'tuned_on_v4_test': False,
        'weighting': {'W3': [0.4, 0.3, 0.3], 'DenseNet_V3B_ConvNeXt': [0.3, 0.7]},
        'v3f_note': 'Trusted anatomical weights where present; missing annotations weight=1',
        'patient_ids_unknown_historically': 2010,
    }, indent=2), encoding='utf-8')
    print('Outputs:', EVAL, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='Verify frozen split and prepare compatibility CSVs only')
    parser.add_argument('--evaluate', action='store_true', help='Evaluate all completed V4 models')
    parser.add_argument('--worker', choices=NAMES, help='Internal: train exactly one model')
    args = parser.parse_args()
    sys.path.insert(0, str(EXP))
    frames, _ = check_splits()
    build_training_inputs(frames)
    print('V5 splits: train=5132, valid=634, test=515; SHA/group verified', flush=True)
    if args.check:
        print('CHECK SUCCESS. No training and no evaluation.', flush=True)
        return
    if args.worker:
        worker(args.worker)
        return
    if args.evaluate:
        raise RuntimeError(
            "V5 TEST evaluation disabled during training."
        )
    # Interactive console + common TXT, line-by-line. Sequential subprocesses.
    LOG.parent.mkdir(parents=True, exist_ok=True)
    def echo(s):
        print(s, flush=True)
        with LOG.open('a', encoding='utf-8') as f:
            f.write(s + '\n')
    echo('\n' + '='*80 + '\nV4 ALL CLASSIFIERS: ' + datetime.now().isoformat() + '\n' + '='*80)
    for ix, name in enumerate(NAMES, 1):
        if completed(name):
            echo(f'[{ix}/10] {name} already completed; SKIP')
            continue
        echo(f'[{ix}/10] START {name}')
        cmd = [sys.executable, '-u', str(Path(__file__).resolve()), '--worker', name]
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', bufsize=1)
        for line in proc.stdout:
            echo(line.rstrip('\r\n'))
        code = proc.wait()
        if code:
            raise RuntimeError(f'{name}: exit code {code}. See {LOG}')
        if not completed(name):
            raise RuntimeError(f'{name}: subprocess exited but completion flag missing')
        echo(f'[{ix}/10] COMPLETE {name}')
    echo('ALL 10 V5 MODELS COMPLETE. TEST NOT EVALUATED.')


if __name__ == '__main__':
    main()
