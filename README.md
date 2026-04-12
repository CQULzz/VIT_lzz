# VIT_lzz

A simple Vision Transformer project for MNIST handwritten digit classification.

## Files

- `ViT.py`: model definition
- `VITrun.py`: training script
- `forfun.py`: single-image inference script
- `vit_mnist_checkpoint.pth`: trained checkpoint

## Run

Train:

```bash
python3 VITrun.py
```

Predict one image:

```bash
python3 forfun.py --image /path/to/image.png
```
