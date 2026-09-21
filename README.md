# GEAR

Minimal GEAR code with a Transolver backbone for DrivAerML. The backbone and
data conventions follow the official [Transolver](https://github.com/thuml/Transolver)
and [GeoPT](https://github.com/Physics-Scaling/GeoPT) implementations.

Install the training and raw-data preprocessing dependencies with
`pip install -r requirements.txt`.

Download and preprocess [DrivAerML](https://huggingface.co/datasets/neashton/drivaerml)
(CC BY-SA 4.0), following GeoPT:

```bash
python preprocess.py --raw-root ./raw --output ./processed
```

This downloads missing raw files for the fixed train/test cases and writes
`x_i.npy` (`[xyz, sdf, normal/direction]`) and `y_i.npy` (`[pressure, velocity]`).
Raw volume files are about 50 GB per case; existing files are reused.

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
