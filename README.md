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
