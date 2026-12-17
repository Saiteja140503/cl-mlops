"""Export YOLO weights to ONNX and verify graph + ONNX Runtime inference."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def export_and_verify(weights: Path, imgsz: int = 640) -> Path:
    """Export a PyTorch YOLO checkpoint to ONNX and verify with onnx + onnxruntime."""
    import onnx
    import onnxruntime as ort
    from ultralytics import YOLO

    model = YOLO(str(weights))
    onnx_path = Path(model.export(format="onnx", imgsz=imgsz, simplify=True))
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    dummy = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
    outputs = sess.run(None, {inp.name: dummy})
    if not outputs:
        raise RuntimeError("ONNX Runtime returned empty outputs")
    return onnx_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export and verify YOLO ONNX model.")
    parser.add_argument("--weights", type=Path, default=Path("models/yolo-detector/best.pt"))
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    out = export_and_verify(args.weights, imgsz=args.imgsz)
    print(f"Verified ONNX export -> {out}")
