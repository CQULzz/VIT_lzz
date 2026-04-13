# VIT_lzz

Vision Transformer project for MNIST handwritten digit classification, including:

- a ViT model implemented from scratch in PyTorch
- a training script with periodic evaluation and checkpoint saving
- a single-image inference script
- a Tkinter drawing board for interactive prediction
- a trained checkpoint committed in the repository

## Current Model

The latest committed checkpoint is `vit_mnist_checkpoint.pth`.

Checkpoint config:

- `d_model = 128`
- `num_heads = 4`
- `dff = 256`
- `dropout = 0.01`
- `num_patches = 49`

Latest measured MNIST test result for this checkpoint:

- `test_acc = 98.44%`
- `test_loss = 0.0581`

## Project Files

- `ViT.py`: ViT model definition, including patch embedding, multi-head self-attention, feed-forward layers, encoder blocks, and classification head.
- `VITrun.py`: training script. It patchifies `28x28` MNIST images into `49 x 16` patch tokens, trains the model, evaluates on the test set every 5 epochs, and saves checkpoints.
- `forfun.py`: single-image inference script for a `28x28` grayscale input image.
- `MyTransDraw.py`: interactive drawing UI for handwritten digit prediction.
- `vit_mnist_checkpoint.pth`: latest trained model checkpoint.

## Environment

Recommended Python packages:

```bash
pip install torch torchvision pillow
```

## Training

Run training:

```bash
python3 VITrun.py
```

Training behavior:

- MNIST images are normalized to roughly `[-1, 1]`
- each image is split into `7 x 7 = 49` real `4x4` patches
- the model is evaluated on the test set every 5 epochs
- every 5 epochs, two checkpoints are saved:
  - `vit_mnist_checkpoint_epoch_<N>.pth`
  - `vit_mnist_checkpoint.pth` updated to the latest checkpoint

## Test / Evaluation

The training script prints test metrics every 5 epochs automatically.

If you want to evaluate an existing checkpoint manually, load the checkpoint config and apply the same patchify logic used in `VITrun.py`.

## Single Image Inference

Predict one image:

```bash
python3 forfun.py --image /path/to/image.png
```

The image will be:

- converted to grayscale
- resized to `28x28`
- normalized with the same preprocessing as training

## Drawing Board

Run the interactive drawing app:

```bash
python3 MyTransDraw.py
```

Features:

- draw a digit on the canvas
- preview the processed `28x28` input
- view prediction confidence
- inspect top candidate classes

## Notes

- This repository is focused on a compact educational ViT, not a heavily optimized benchmark model.
- On MNIST, a CNN often reaches higher accuracy more easily because convolution provides a stronger local inductive bias.
- This implementation is useful for understanding how patchify, CLS token classification, and Transformer encoder blocks work end-to-end.
