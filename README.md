# CLIP Image-Only Person ReID (Prompt Learning)

Image-only person re-identification using CLIP ViT-B/16 with learnable prompt tokens.

## Highlights

- Backbone: CLIP ViT-B/16
- Prompt learning: 16 learnable context tokens per identity class
- Losses: CrossEntropy (ID) + Triplet + Image-Text Contrastive (ITC)
- Sampler: RandomIdentitySampler (4 instances per identity)
- Dataset: Market-1501
- Reported result: **94.48% Rank-1**, **87.16% mAP**

## Repository Structure

```text
.
├── image_reid_train.py                # training + evaluation script
├── requirements.txt                   # Python dependencies
├── notebooks/
│   └── image_reid_training.ipynb      # notebook version
├── assets/
│   └── results/
│       ├── result_1.png
│       ├── result_2.png
│       └── result_3.png
└── README.md
```

> Note: Model checkpoints (`*.pth`) and dataset files are ignored in git.

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate

pip install -r requirements.txt
```

## Train

```bash
python image_reid_train.py
```

## Evaluate

```bash
python image_reid_train.py --eval --checkpoint weights/best_model.pth
```
*(If the local file `weights/best_model.pth` is not found, the script will automatically download the pre-trained weights from Hugging Face: `prasish17/clip-image-query`)*

## Visual Retrieval

```bash
python image_reid_train.py --eval --checkpoint weights/best_model.pth --visualize
```

## Notes

- The script automatically downloads Market-1501 if not found.
- Default data directory is `./data`.
- Best checkpoint is saved under `weights/best_model.pth`.
