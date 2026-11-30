# Parking Spot Occupancy Recognition

Code and trained models for *Toward Parking Spot Occupancy Recognition: A Self-Supervised Approach*, published at IEEE SMC 2026.

[IEEE Xplore](https://ieeexplore.ieee.org/document/11788315) · [arXiv](https://arxiv.org/abs/2606.20886) · [Trained models](https://huggingface.co/LoanMaikon/Parking-Spot-Occupancy-Recognition)

## Training pipeline

The method classifies parking spots as vacant or occupied using labels from source parking lots and unlabeled images to adapt to a target lot. We evaluate on PKLot, CNRPark-EXT, and PLds.

1. **ImageNet pre-training.** Initialize a ResNet-50 with the public [SimCLR weights](https://github.com/google-research/simclr), [converted to PyTorch](https://github.com/tonylins/simclr-converter).
2. **Self-supervised adaptation.** Fine-tune the encoder with [SimCLR](SimCLR/README.md) on unlabeled parking spot images.
3. **Supervised fine-tuning.** Train the classifier and fine-tune the encoder on labeled images from source parking lots. See [Supervised](Supervised/README.md).

At deployment, a general model runs initially. Unlabeled images collected at the new lot are then used in stage 2 to train a specialized model. The [tools](tools/) directory contains scripts for data processing and evaluation on edge devices.

## Citation

```bibtex
@inproceedings{kujavski2026toward,
  title = {Toward Parking Spot Occupancy Recognition: A Self-Supervised Approach},
  author = {Luan Marko {Kujavski} and Rayson {Laroca} and Paulo Lisboa {Almeida}},
  year = {2026},
  month = {Oct},
  booktitle = {IEEE International Conference on Systems, Man, and Cybernetics (SMC)},
  volume = {},
  number = {},
  pages = {318-323},
  doi = {10.1109/SMC63593.2026.11788315},
  issn = {}
}
```
