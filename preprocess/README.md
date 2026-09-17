# DrivAerML preprocessing

This pipeline follows the DrivAerML preprocessing in the
[official GeoPT repository](https://github.com/Physics-Scaling/GeoPT/tree/main/data_preprocess).
The raw dataset is hosted at
[neashton/drivaerml](https://huggingface.co/datasets/neashton/drivaerml)
under CC BY-SA 4.0. The complete dataset is about 31 TB; download only the runs
needed for an experiment.

```bash
pip install numpy scikit-learn pyvista huggingface_hub

# 1. Download selected raw VTP/VTU files and join the two volume parts.
python preprocess/download_drivaerml.py --run-ids 1-5 \
  --output ./raw --include-volume --join-volume

# 2. Export GeoPT-style part0 NPY arrays (20 surface / 400 volume parts).
python preprocess/export_parts.py --run-ids 1-5 \
  --raw-root ./raw --output ./parts

# 3. Apply GeoPT geometry alignment, SDF construction, crop, and sampling.
python preprocess/drivaerml.py \
  --surf_root ./parts/Surface_data \
  --vol_root ./parts/Volume_data \
  --save_root ./processed --max_runs 5
```

The final directory contains `x_i.npy` (`[xyz, sdf, normal]`) and `y_i.npy`
(`[pressure, velocity]`), which are read directly by `train.py` and `test.py`.

