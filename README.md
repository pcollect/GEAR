# GEAR

GEAR with Transolver on DrivAerML.

## Setup

```bash
pip install -r requirements.txt
```

## Data

Download and preprocess [DrivAerML](https://huggingface.co/datasets/neashton/drivaerml):

```bash
python preprocess.py --raw-root ./raw --output ./processed
```

## Training

```bash
python train.py --data-root /path/processed \
  --output checkpoints/transolver_gear.pt
```

## Evaluation

```bash
python test.py --data-root /path/processed \
  --checkpoint checkpoints/transolver_gear.pt
```

## Acknowledgements

This code builds on [Transolver](https://github.com/thuml/Transolver)
and [GeoPT](https://github.com/Physics-Scaling/GeoPT).
