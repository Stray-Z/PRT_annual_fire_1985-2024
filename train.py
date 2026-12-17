#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train UMNet for wildfire-related forest-loss mapping (final 7:2:1 recipe).

Final training configuration used for the released model
--------------------------------------------------------
* Data       : 2,112 paired 512x512 patches (2017 and 2018 annual Landsat
               composites + Fire_GFL reference labels), split 7:2:1 with
               seed 42 -> 1,478 train / 423 val / 211 test (splits/split_721.json).
* Input      : 3-channel 8-bit PNG (red, NIR, SWIR2), ImageNet mean/std
               normalization.
* Labels     : PNG mask, 1 = wildfire-related forest loss (class 0),
               2 = non-fire class (class 1); all other pixels = ignored (-100).
* Augment    : random horizontal flip and random vertical flip, p = 0.5 each,
               applied to the training split only.
* Loss       : CrossEntropy + Focal(gamma=2) + Lovasz-Softmax (equal weights),
               ignore_index = -100.
* Optimizer  : Adam, lr0 = 1e-3, weight_decay = 1e-9, batch_size = 8,
               lr halved every 40 epochs, 150 epochs (best epoch = 82,
               selected by validation mIoU).
* Precision  : mixed precision (CUDA) + gradient scaling.
* Selection  : checkpoint with the highest validation mIoU.

Class indices: 0 = wildfire-related forest loss, 1 = non-fire.

Usage
-----
python train.py --data-root /path/to/data721 \
    --split splits/split_721.json \
    --out-dir runs/umnet_721
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
try:
    from torch.amp import GradScaler, autocast
    _TORCH_AMP = True
except ImportError:  # PyTorch < 2.3
    from torch.cuda.amp import GradScaler, autocast
    _TORCH_AMP = False


def make_grad_scaler():
    if _TORCH_AMP:
        try:
            return GradScaler('cuda')
        except TypeError:
            return GradScaler()
    return GradScaler()


def amp_context():
    if _TORCH_AMP:
        try:
            return autocast('cuda')
        except TypeError:
            return autocast()
    return autocast()
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.UMNet import UMNet
from utils.focal_loss import FocalLoss
from utils.lovasz_losses import lovasz_softmax


def build_parser():
    p = argparse.ArgumentParser(description='Train UMNet (7:2:1 split, final recipe).')
    p.add_argument('--data-root', required=True,
                   help='Directory containing image/ and mask/ subfolders with the 2,112 PNG patches.')
    p.add_argument('--split', default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                   'splits', 'split_721.json'),
                   help='JSON file with train/val/test patch name lists.')
    p.add_argument('--out-dir', required=True, help='Output directory for logs, checkpoint and results.json.')
    p.add_argument('--epochs', type=int, default=150)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=1e-9)
    p.add_argument('--lr-step', type=int, default=40, help='Halve lr every N epochs.')
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--no-aug', action='store_true', help='Disable hflip/vflip augmentation.')
    p.add_argument('--seed', type=int, default=None,
                   help='Optional seed for torch/numpy/random. Not fixed in the original run.')
    return p


class PatchDataset(Dataset):
    """Paired image/mask PNG patches.

    image/: 512x512 RGB PNG (8-bit)
    mask/ : 512x512 single-channel PNG; 1 = wildfire loss (class 0),
            2 = non-fire (class 1), all other values ignored (-100).
    """

    NORM = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    def __init__(self, names, data_root, augment=False):
        self.names = names
        self.data_root = data_root
        self.augment = augment

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        img = Image.open(os.path.join(self.data_root, 'image', n)).convert('RGB')
        m = np.array(Image.open(os.path.join(self.data_root, 'mask', n)))
        target = np.full(m.shape, -100, dtype=np.int16)  # int16 required to hold -100
        target[m == 1] = 0   # wildfire-related forest loss
        target[m == 2] = 1   # non-fire
        if self.augment:
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                target = target[:, ::-1].copy()
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_TOP_BOTTOM)
                target = target[::-1, :].copy()
        return self.NORM(img), torch.from_numpy(target).long()


def _prf_iou(tp, fp, fn):
    e = 1e-9
    p = tp / (tp + fp + e)
    r = tp / (tp + fn + e)
    f1 = 2 * p * r / (p + r + e)
    iou = tp / (tp + fp + fn + e)
    return p, r, f1, iou


def binary_metrics(conf):
    """Metrics from bincount(labels * 2 + preds) with labels/preds in {0, 1}.

    conf = [n(lab0,pred0), n(lab0,pred1), n(lab1,pred0), n(lab1,pred1)]
    Class 0 = wildfire-related forest loss, class 1 = non-fire.
    """
    conf = np.asarray(conf, dtype=np.int64)
    n00, n01, n10, n11 = conf  # nXY: label X, prediction Y

    # Positive class = fire (class 0): TP=n00, FN=n01, FP=n10
    p0, r0, f0, iou0 = _prf_iou(float(n00), float(n10), float(n01))
    # Positive class = non-fire (class 1): TP=n11, FN=n10, FP=n01
    p1, r1, f1, iou1 = _prf_iou(float(n11), float(n01), float(n10))
    oa = (n00 + n11) / float(conf.sum())

    return dict(
        conf=conf.tolist(),
        fire=dict(P=round(100 * p0, 2), R=round(100 * r0, 2),
                  F1=round(100 * f0, 2), IoU=round(100 * iou0, 2)),
        nonfire=dict(P=round(100 * p1, 2), R=round(100 * r1, 2),
                     F1=round(100 * f1, 2), IoU=round(100 * iou1, 2)),
        macro=dict(P=round(50 * (p0 + p1), 2),
                   R=round(50 * (r0 + r1), 2),
                   F1=round(50 * (f0 + f1), 2)),
        mIoU=round(50 * (iou0 + iou1), 2),
        OA=round(100 * oa, 2),
    )


def evaluate_model(net, names, data_root, device, batch_size, workers):
    net.eval()
    conf = np.zeros(4, dtype=np.int64)
    loader = DataLoader(PatchDataset(names, data_root, augment=False),
                        batch_size=batch_size, shuffle=False,
                        num_workers=workers)
    with torch.no_grad():
        for img, mask in loader:
            pred = net(img.to(device)).argmax(1).cpu().numpy().ravel()
            lab = mask.numpy().ravel()
            valid = lab >= 0
            conf += np.bincount(lab[valid] * 2 + pred[valid], minlength=4)
    return binary_metrics(conf)


def main():
    args = build_parser().parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    sp = json.load(open(args.split, 'r', encoding='utf-8'))
    print(f"train {len(sp['train'])} / val {len(sp['val'])} / test {len(sp['test'])}", flush=True)

    dev = torch.device(args.device)
    net = UMNet(3, 2).to(dev)
    crit = nn.CrossEntropyLoss(ignore_index=-100)
    foc = FocalLoss(gamma=2, ignore_index=-100)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = make_grad_scaler()

    tr_loader = DataLoader(
        PatchDataset(sp['train'], args.data_root, augment=not args.no_aug),
        batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, drop_last=True, pin_memory=True)

    best, best_ep = -1.0, -1
    ckpt_path = os.path.join(args.out_dir, 'umnet_best.pth')
    log = open(os.path.join(args.out_dir, 'train_log.txt'), 'w')

    for ep in range(1, args.epochs + 1):
        lr = args.lr * (0.5 ** (ep // args.lr_step))
        for g in opt.param_groups:
            g['lr'] = lr
        net.train()
        t0 = time.time()
        s = 0.0
        n = 0
        for img, mask in tr_loader:
            img = img.to(dev, non_blocking=True)
            mask = mask.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with amp_context():
                out = net(img)
            out = out.float()
            loss = (crit(out, mask)
                    + foc(out, mask)
                    + lovasz_softmax(F.softmax(out, 1), mask, ignore=-100))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            s += float(loss.detach())
            n += 1

        m = evaluate_model(net, sp['val'], args.data_root, dev,
                           args.batch_size, args.workers)
        line = (f"ep {ep:3d}/{args.epochs} lr {lr:.1e} | train loss {s / max(1, n):.4f} | "
                f"val mIoU {m['mIoU']:.2f} OA {m['OA']:.2f} | {time.time() - t0:.1f}s")
        print(line, flush=True)
        log.write(line + '\n')
        log.flush()
        if m['mIoU'] > best:
            best, best_ep = m['mIoU'], ep
            torch.save({'epoch': ep, 'model_state_dict': net.state_dict(),
                        'best_miou': best, 'split_seed': sp.get('seed'),
                        'aug': 'none' if args.no_aug else 'hflip+vflip'},
                       ckpt_path)

    print(f"\nBest epoch {best_ep}, val mIoU {best:.2f}", flush=True)
    ck = torch.load(ckpt_path, map_location=dev)
    net.load_state_dict(ck['model_state_dict'])

    res = {
        'seed': sp.get('seed'), 'best_epoch': best_ep, 'val_miou': best,
        'n_train': len(sp['train']), 'n_val': len(sp['val']), 'n_test': len(sp['test']),
        'batch': args.batch_size, 'lr0': args.lr, 'weight_decay': args.weight_decay,
        'epochs': args.epochs, 'lr_step': args.lr_step,
        'aug': 'none' if args.no_aug else 'hflip+vflip',
        'test': evaluate_model(net, sp['test'], args.data_root, dev, args.batch_size, args.workers),
        'val': evaluate_model(net, sp['val'], args.data_root, dev, args.batch_size, args.workers),
        'train_seen': evaluate_model(net, sp['train'][:200], args.data_root, dev, args.batch_size, args.workers),
    }
    with open(os.path.join(args.out_dir, 'results.json'), 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print('\n=== Test split (211 patches, not used for training or selection) ===', flush=True)
    print(json.dumps(res['test'], indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
