# UMNet: Mapping wildfire-related forest loss in mainland Portugal

This code package is released with the dataset **PRT_FireLoss_1985–2024** (mainland  
Portugal, 30 m). UMNet is a two-class encoder–decoder segmentation network extended  
from U-Net with residual blocks and a Multi-Scale Adaptive Spatial Attention Gate  
(MASAG). The model was trained using 2017 and 2018 annual Landsat composites and  
Fire_GFL reference labels and applied to annual composites for 2001–2024; for 1985–2000  
it was transferred to historical candidate disturbance areas for reconstruction.

---

## 1. Repository structure

```
UMNet_training_code/
├── README.md                       # English documentation
├── requirements.txt
├── train.py                        # training script
├── evaluate.py                     # evaluation script
├── models/
│   └── UMNet.py                    # UMNet architecture
├── utils/
│   ├── focal_loss.py               # FocalLoss
│   └── lovasz_losses.py            # Lovász-Softmax loss
├── splits/
│   └── split_721.json              # fixed split: 1,478 / 423 / 211
├── results/
│   ├── original_results721b.json   # metrics written by the original training run
│   └── results721b_corrected.json  # same confusion matrices with corrected class names
└── dataset/                        # training dataset (2,112 patch pairs)
    ├── image/                      # 2,112 RGB PNG patches (512 × 512)
    └── mask/                       # 2,112 single-channel PNG labels (values 0/1/2)
```

---

## 2. Input data

### 2.1 Annual Landsat composites

Annual median composites were generated in Google Earth Engine from Landsat 5, 7 and 8  
Collection 2 Tier 1 surface-reflectance imagery, retaining the red, near-infrared (NIR)  
and shortwave-infrared 2 (SWIR2) bands as model inputs. For training, the 2017 and 2018  
composites were cropped into 512 × 512 8-bit RGB PNG patches (`image/*.png`) and  
normalized with ImageNet statistics: mean `(0.485, 0.456, 0.406)`, standard deviation  
`(0.229, 0.224, 0.225)`.

### 2.2 Fire_GFL reference labels

The reference labels for model training were derived from the **Fire_GFL (Global Forest  
Loss Due to Fire)** product.

- **Version**: the Fire_GFL annual product downloaded in **July 2025** (the then-current  
  release covering 2001–2024; the **2017 and 2018** layers were used for model training).
- **Download source**: <https://glad.umd.edu/index.php/dataset/Fire_GFL/>
- **Citation**: Tyukavina, A. et al. Global Trends of Forest Loss Due to Fire From 2001  
  to 2019. *Frontiers in Remote Sensing* 3, 825190 (2022).

For each training patch, the aligned Fire_GFL layer was saved as a single-channel PNG  
(`mask/*.png`):

| Raw mask PNG value | Training target code | Meaning                                       |
| ------------------ | -------------------- | --------------------------------------------- |
| `1`                | `0`                  | Wildfire-related forest loss (positive class) |
| `2`                | `1`                  | Non-fire class                                |
| Other (`0`, etc.)  | `-100`               | Ignored in loss computation                   |

Background / unlabeled pixels are thus ignored in all three loss terms  
(cross-entropy, Focal and Lovász; `ignore_index = -100`).

### 2.3 Patch dataset and split

The 2017/2018 composites and Fire_GFL labels were cropped into 512 × 512 patches with no  
vertical overlap and 10% horizontal overlap, yielding **2,112 image–label pairs**. They  
were randomly split 7:2:1 with **seed 42**:

| Subset                    | Patches |
| ------------------------- | ------: |
| Training (`train`)        |   1,478 |
| Validation (`val`)        |     423 |
| Independent test (`test`) |     211 |

The exact file lists are provided in `splits/split_721.json` (`train` / `val` / `test`).  
The test split was not used for parameter optimization or checkpoint selection. The  
original training run did not set an additional random seed for parameter  
initialization or shuffling (a fixed seed can be supplied via `--seed` in `train.py` if  
desired).

Required directory layout for `--data-root`:

```
<data-root>/
├── image/   # 2,112 RGB PNG patches (512 × 512)
└── mask/    # 2,112 single-channel PNG labels, file names matching image/
```

---

## 3. Environment

- Python 3.9 or later
- PyTorch + CUDA (mixed precision); the reported model was trained on an NVIDIA  
  GeForce RTX 4090 (24 GB)
- torchvision, NumPy, Pillow

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 4. Training

Run from the package root:

```bash
python train.py \
  --data-root /path/to/data721 \
  --split splits/split_721.json \
  --out-dir runs/umnet_721 \
  --epochs 150 --batch-size 8 --lr 1e-3 --weight-decay 1e-9 --workers 12
```

Final training configuration (defaults in `train.py`):

| Item                 | Setting                                                                                        |
| -------------------- | ---------------------------------------------------------------------------------------------- |
| Input                | 512 × 512 × 3 patches (Red, NIR, SWIR2; 8-bit scaled to 0–1, then ImageNet normalization)      |
| Output               | 2 classes: 0 = wildfire-related forest loss, 1 = non-fire                                      |
| Network              | `UMNet(in_channels=3, num_classes=2, base_c=64)`, trained from scratch (no pretrained weights) |
| Batch size           | 8                                                                                              |
| Epoch                | 200                                                                                            |
| Optimizer            | Adam, initial learning rate 1e-3, weight decay 1e-9                                            |
| LR schedule          | halved every 40 epochs: `lr = 1e-3 × 0.5^(epoch // 40)`                                        |
| Loss                 | `CE + Focal(γ=2) + Lovász-Softmax`, equal weights (1:1:1), `ignore_index=-100`                 |
| Mixed precision      | `autocast` + `GradScaler` on CUDA                                                              |
| Checkpoint selection | validation mIoU computed after each epoch; checkpoint with the **highest mIoU** retained       |
| DataLoader           | training: `num_workers=12`, `drop_last=True`, `pin_memory=True`                                |

Notes:

- The `mean` reduction of `FocalLoss` averages only over non-ignored pixels; otherwise a  
  large amount of `-100` background in sparse-label patches would dilute the loss by  
  tens of times.
- `lovasz_softmax` is called with `ignore=-100`, so background pixels do not contribute  
  to the Lovász loss.
- `--out-dir` receives `train_log.txt`, `umnet_best.pth` (best validation mIoU  
  checkpoint), and `results.json`.

---

## 5. Accuracy evaluation

```bash
python evaluate.py \
  --data-root /path/to/data721 \
  --split splits/split_721.json \
  --checkpoint runs/umnet_721/umnet_best.pth \
  --parts val test train200
```

Class indices: **0 = wildfire-related forest loss, 1 = non-fire**. `train200` evaluates  
only the first 200 training patches and is intended as a sanity check.

### Results of the released weights

| Subset     |   n | Class             | Precision (%) | Recall (%) | F1 (%) | IoU (%) |
| ---------- | --: | ----------------- | ------------: | ---------: | -----: | ------: |
| Validation | 423 | Wildfire loss (0) |         91.11 |      83.77 |  87.28 |   77.44 |
| Validation | 423 | Non-fire (1)      |         85.20 |      91.95 |  88.45 |   79.29 |
| Test       | 211 | Wildfire loss (0) |         89.47 |      86.46 |  87.94 |   78.47 |
| Test       | 211 | Non-fire (1)      |         86.40 |      89.43 |  87.89 |   78.40 |

Macro and overall metrics:

| Subset     | Macro P (%) | Macro R (%) | Macro F1 (%) | mIoU (%) | OA (%) |
| ---------- | ----------: | ----------: | -----------: | -------: | -----: |
| Validation |       88.15 |       87.86 |        87.87 |    78.36 |  87.89 |
| Test       |       87.94 |       87.94 |        87.91 |    78.44 |  87.91 |

**Important note on per-class metrics.** The original training script  
(`archive/original_train721b_server.py`) stored the confusion counts as  
`[n(true 0, pred 0), n(true 0, pred 1), n(true 1, pred 0), n(true 1, pred 1)]` =  
`[n00, n01, n10, n11]`, but unpacked them in the reverse order and treated `conf[3]` as  
the fire-class TP. As a result, the per-class Precision / Recall / F1 / IoU under the  
`"fire"` and `"nonfire"` keys in `results/original_results721b.json` are swapped. Macro  
averages, mIoU, OA, checkpoint selection and the trained weights are unaffected (these  
metrics are symmetric with respect to the two classes). The tables above and  
`results/results721b_corrected.json` report the values with the true class names.

---

## 6. Released training dataset (`dataset/`)

- **Location**: `dataset/image/` and `dataset/mask/`, each with 2,112 512 × 512 PNG files
  having identical file names; together they cover exactly the 1,478 + 423 + 211 patches
  listed in `splits/split_721.json`. The `--data-root` argument of `train.py` /
  `evaluate.py` can point directly to `dataset/`.
- **image**: 3-band RGB 8-bit PNG patches from the 2017/2018 annual Landsat median
  composites (Red, NIR, SWIR2), normalized with ImageNet statistics before entering the
  model.
- **mask**: single-channel PNG labels (values 0/1/2): `1` = wildfire-related forest loss
  (training class 0); `2` = non-fire class (training class 1); `0` (and any other value)
  = background / unlabeled, mapped to `-100` and ignored by the losses during training.
- **Source and construction**: the 2017/2018 Landsat composites were aligned with
  Fire_GFL (downloaded July 2025; see Section 2.2) and cropped into 512 × 512 patches
  (10% horizontal overlap, no vertical overlap), yielding 2,112 pairs; split 7:2:1 with
  seed 42. This folder does not include the raw annual Landsat composites, the original
  Fire_GFL rasters, or the model checkpoint; see `dataset/README.md` for details.

---

## 7. Related data sources

- Landsat 5/7/8 Collection 2 Tier 1 surface reflectance (Red, NIR, SWIR2), obtained and  
  processed in Google Earth Engine.
- Fire_GFL (**downloaded July 2025**): <https://glad.umd.edu/index.php/dataset/Fire_GFL/>
- ICNF official burned-area polygons (*Áreas ardidas*) were used only for historical  
  validation in the manuscript and are not required for training.
