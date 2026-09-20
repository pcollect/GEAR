# GEAR

Minimal GEAR code with a Transolver backbone for DrivAerML. The backbone and
data conventions follow the official [Transolver](https://github.com/thuml/Transolver)
and [GeoPT](https://github.com/Physics-Scaling/GeoPT) implementations.

Install the training and raw-data preprocessing dependencies with
`pip install -r requirements.txt`.

Download and preprocess raw DrivAerML:

See [`preprocess/README.md`](preprocess/README.md). The implementation follows
the official GeoPT preprocessing and links to the original DrivAerML download.

The output is `x_i.npy` with `[xyz, sdf, normal]` and `y_i.npy` with
`[pressure, velocity]`.

Train:

```bash
python train.py --data-root /path/processed \
  --output checkpoints/transolver_gear.pt
```

Test on full meshes:

```bash
python test.py --data-root /path/processed \
  --checkpoint checkpoints/transolver_gear.pt
```

Both scripts use the fixed DrivAerML split in `splits/drivaerml.json`.
Training uses the paper setting: 100 training cases, 70,000 points per case,
seed 20260727, AdamW, OneCycleLR, and 200 fixed epochs. There is no validation
split, early stopping, or best-checkpoint selection; `train.py` saves the final
epoch and `test.py` evaluates the 20 held-out cases separately. GEAR is applied
at the lifted representation (layer 0) with resolutions 4/8 and budget 0.16.
