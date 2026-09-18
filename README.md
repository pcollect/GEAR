# GEAR

Minimal GEAR code with a Transolver backbone for DrivAerML.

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
