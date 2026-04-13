import argparse
from pathlib import Path

import torch
import torchvision.transforms as tf
from PIL import Image

from ViT import ViT


def build_model_from_checkpoint(ckpt_path: Path) -> ViT:
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    config = checkpoint.get("config")
    if not config:
        raise ValueError("Checkpoint is missing 'config' for model reconstruction.")

    model = ViT(
        config["d_model"],
        config["num_heads"],
        config["dff"],
        config["dropout"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def load_image_tensor(image_path: Path) -> torch.Tensor:
    # Keep the same preprocessing as training.
    transform = tf.Compose(
        [
            tf.Grayscale(num_output_channels=1),
            tf.Resize((28, 28)),
            tf.ToTensor(),
            tf.Normalize((0.5,), (0.5,)),
        ]
    )
    image = Image.open(image_path)
    tensor = transform(image)  # (1, 28, 28)
    return tensor


def predict(model: ViT, image_tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    model = model.to(device)
    image_tensor = image_tensor.to(device).unsqueeze(0)
    num_patches = 49
    with torch.no_grad():
        patches_per_side = int(num_patches ** 0.5)
        patch_h = image_tensor.size(2) // patches_per_side
        patch_w = image_tensor.size(3) // patches_per_side
        patches = image_tensor.reshape(
            image_tensor.size(0),
            patches_per_side,
            patch_h,
            patches_per_side,
            patch_w,
        )
        patches = patches.permute(0, 1, 3, 2, 4)
        patches = patches.reshape(image_tensor.size(0), num_patches, patch_h * patch_w)
        logits = model(patches)
    return logits.squeeze(0).cpu()


def main() -> None:
    parser = argparse.ArgumentParser(description="ViT MNIST single-image inference")
    parser.add_argument(
        "--image",
        required=True,
        help="Path to a single image file (png/jpg).",
    )
    parser.add_argument(
        "--ckpt",
        default=str(Path(__file__).with_name("vit_mnist_checkpoint.pth")),
        help="Path to the checkpoint file.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device to run on, e.g. cpu or cuda.",
    )
    args = parser.parse_args()

    image_path = Path(args.image)
    ckpt_path = Path(args.ckpt)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device(args.device)
    model = build_model_from_checkpoint(ckpt_path)
    image_tensor = load_image_tensor(image_path)
    logits = predict(model, image_tensor, device)

    probs = torch.softmax(logits, dim=0)
    pred = int(torch.argmax(probs).item())
    top_prob = float(probs[pred].item())

    print(f"Prediction: {pred}")
    print(f"Confidence: {top_prob:.4f}")


if __name__ == "__main__":
    main()
