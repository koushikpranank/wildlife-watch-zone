"""Fine-tune a compact detector on training hardware and export for CPU deployment."""

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="YOLO dataset YAML, with separate train, validation and test splits")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--device", default="cpu", help="Training device, for example cpu, mps, or 0 for CUDA")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--freeze", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0, help="Training data-loader workers per device")
    parser.add_argument("--lr0", type=float, default=0.001, help="Initial AdamW learning rate")
    parser.add_argument("--close-mosaic", type=int, default=10,
                        help="Disable mosaic during this many final epochs")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(4)
    settings.update({"mlflow": False, "wandb": False, "tensorboard": False})
    model = YOLO(args.model)
    model.train(data=str(args.data.resolve()), device=args.device, epochs=args.epochs, imgsz=args.imgsz,
                batch=args.batch, freeze=args.freeze, workers=args.workers, project=str(args.output.resolve()),
                name="candidate", seed=42, optimizer="AdamW", lr0=args.lr0, close_mosaic=args.close_mosaic,
                cache=False, plots=False)
    best = Path(model.trainer.best)
    if not best.is_file():
        raise FileNotFoundError(f"Training did not write {best}.")
    torch.set_num_threads(2)
    path = YOLO(str(best)).export(format="onnx", imgsz=416, opset=17, device="cpu", dynamic=True, simplify=False)
    print(f"CPU model: {path}")


if __name__ == "__main__":
    main()
