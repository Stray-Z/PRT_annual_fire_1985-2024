#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate a trained UMNet checkpoint on the 7:2:1 split.

Class indices: 0 = wildfire-related forest loss, 1 = non-fire.

Usage
-----
python evaluate.py --data-root /path/to/data721 \
    --split splits/split_721.json \
    --checkpoint runs/umnet_721/umnet_best.pth \
    --parts val test train200
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.UMNet import UMNet
from train import evaluate_model


def build_parser():
    p = argparse.ArgumentParser(description='Evaluate a UMNet checkpoint.')
    p.add_argument('--data-root', required=True)
    p.add_argument('--split', default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                   'splits', 'split_721.json'))
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--parts', nargs='+', default=['val', 'test', 'train200'],
                   choices=['val', 'test', 'train200'])
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out', default=None, help='Optional path to save metrics JSON.')
    return p


def main():
    args = build_parser().parse_args()
    dev = torch.device(args.device)
    net = UMNet(3, 2).to(dev).eval()
    ck = torch.load(args.checkpoint, map_location=dev)
    state = ck.get('model_state_dict', ck) if isinstance(ck, dict) else ck
    net.load_state_dict(state)
    if isinstance(ck, dict):
        print(f"checkpoint epoch={ck.get('epoch')} best_miou={ck.get('best_miou')}", flush=True)

    sp = json.load(open(args.split, 'r', encoding='utf-8'))
    parts = {
        'val': sp['val'],
        'test': sp['test'],
        'train200': sp['train'][:200],   # first 200 training patches (sanity check only)
    }
    out = {}
    for part in args.parts:
        names = parts[part]
        tag = 'train_seen' if part == 'train200' else part
        m = evaluate_model(net, names, args.data_root, dev, args.batch_size, args.workers)
        out[tag] = m
        print(f"\n[{series_name(part)}] n={len(names)} valid_pixels={sum(m['conf']):,}", flush=True)
        print(f"  fire    (class 0): P {m['fire']['P']:.2f}  R {m['fire']['R']:.2f}  "
              f"F1 {m['fire']['F1']:.2f}  IoU {m['fire']['IoU']:.2f}", flush=True)
        print(f"  nonfire (class 1): P {m['nonfire']['P']:.2f}  R {m['nonfire']['R']:.2f}  "
              f"F1 {m['nonfire']['F1']:.2f}  IoU {m['nonfire']['IoU']:.2f}", flush=True)
        print(f"  macro P {m['macro']['P']:.2f}  R {m['macro']['R']:.2f}  "
              f"F1 {m['macro']['F1']:.2f} | mIoU {m['mIoU']:.2f} | OA {m['OA']:.2f}", flush=True)

    if args.out:
        with open(args.out, 'w', encoding='utf-8') as fh:
            json.dump(out, fh, indent=2, ensure_ascii=False)
        print('\nsaved', args.out, flush=True)


def series_name(part):
    if part == 'train200':
        return 'train (first 200 patches, sanity check only)'
    if part == 'val':
        return 'validation (423 patches)'
    return 'test (211 patches, held out)'


if __name__ == '__main__':
    main()
