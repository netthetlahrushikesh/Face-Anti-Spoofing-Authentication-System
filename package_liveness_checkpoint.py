import argparse
import os
import pickle

import torch

from inference import InferenceEngine


def main():
    parser = argparse.ArgumentParser(description="Wrap a raw liveness model state dict with architecture metadata.")
    parser.add_argument("--model", default="liveness_model.pth", help="Path to the source .pth file.")
    parser.add_argument("--labels", default="label_encoder.pickle", help="Path to the label encoder pickle.")
    parser.add_argument("--out", default="liveness_model_v2.pth", help="Output path for the wrapped checkpoint.")
    args = parser.parse_args()

    checkpoint = torch.load(args.model, map_location="cpu")
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        architecture = InferenceEngine._normalize_architecture(
            checkpoint.get("architecture") or checkpoint.get("model_type") or checkpoint.get("model_name")
        ) or InferenceEngine._infer_architecture_from_state_dict(state_dict)
    else:
        state_dict = checkpoint
        architecture = InferenceEngine._infer_architecture_from_state_dict(state_dict)

    class_names = None
    if os.path.exists(args.labels):
        with open(args.labels, "rb") as f:
            raw_labels = pickle.load(f)
        normalized_mapping = InferenceEngine._normalize_label_encoder(raw_labels)
        if normalized_mapping:
            class_names = [normalized_mapping[idx] for idx in sorted(normalized_mapping)]

    wrapped = {
        "architecture": architecture,
        "state_dict": state_dict,
        "class_names": class_names,
        "num_classes": len(class_names) if class_names else None,
    }

    torch.save(wrapped, args.out)
    print(f"Saved wrapped checkpoint to {os.path.abspath(args.out)}")
    print(f"architecture={architecture}")
    print(f"class_names={class_names}")


if __name__ == "__main__":
    main()
