# GEAR

**[Geometry Conditioning in Neural Operators through Representation Alignment](https://arxiv.org/abs/2612.40622)**<br>
Weihan Zhang\*, Peijia Lin\*, Xuan Zhao, Yuqi Chen, Jun Tao†<br>
**ICLR 2027** · [PDF](https://arxiv.org/pdf/2612.40622) · [arXiv](https://arxiv.org/abs/2612.40622)

<sub>* Equal contribution &nbsp; † Corresponding author</sub>

GEAR aligns local relations in a neural operator's hidden features with those defined by geometry. It runs only during training and leaves the inference architecture unchanged.

![GEAR framework showing how geometry guides representation learning during training](assets/overview.png)

## Transolver on DrivAerML

The [GEAR implementation](gear/core.py) is applied to the lifted features of [Transolver](models/transolver.py).

```bash
pip install -r requirements.txt
python preprocess.py --raw-root ./raw --output ./processed
python train.py --data-root ./processed --output checkpoints/transolver_gear.pt
python test.py --data-root ./processed --checkpoint checkpoints/transolver_gear.pt
```

Preprocessing reads the required blocks from [DrivAerML](https://huggingface.co/datasets/neashton/drivaerml) for the fixed split of 100 training and 20 test cases. Evaluation uses the final checkpoint after 200 epochs.

## Citation

```bibtex
@inproceedings{zhang2027geometry,
  title     = {Geometry Conditioning in Neural Operators through Representation Alignment},
  author    = {Zhang, Weihan and Lin, Peijia and Zhao, Xuan and Chen, Yuqi and Tao, Jun},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2612.40622}
}
```

## Acknowledgements

Our implementation builds on [Transolver](https://github.com/thuml/Transolver) and [GeoPT](https://github.com/Physics-Scaling/GeoPT). See [third-party notices](THIRD_PARTY_NOTICES.txt).
