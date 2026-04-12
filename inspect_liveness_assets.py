import argparse
import os
import pickle

import torch

from inference import InferenceEngine


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu")
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        raw_arch = checkpoint.get("architecture") or checkpoint.get("model_type") or checkpoint.get("model_name")
        state_dict = checkpoint["state_dict"]
        source_format = "checkpoint_wrapper"
        class_names = checkpoint.get("class_names")
        num_classes = checkpoint.get("num_classes")
    else:
        raw_arch = None
        state_dict = checkpoint
        source_format = "raw_state_dict"
        class_names = None
        num_classes = None

    architecture = InferenceEngine._normalize_architecture(raw_arch) or InferenceEngine._infer_architecture_from_state_dict(state_dict)
    return {
        "source_format": source_format,
        "architecture": architecture,
        "state_dict": state_dict,
        "class_names": class_names,
        "num_classes": num_classes,
    }


def load_label_mapping(path):
    if not os.path.exists(path):
        return None

    with open(path, "rb") as f:
        raw = pickle.load(f)
    return InferenceEngine._normalize_label_encoder(raw)


def main():
    parser = argparse.ArgumentParser(description="Inspect the LiveAuth liveness checkpoint and label mapping.")
    parser.add_argument("--model", default="liveness_model.pth", help="Path to the liveness checkpoint.")
    parser.add_argument("--labels", default="label_encoder.pickle", help="Path to the label encoder pickle.")
    args = parser.parse_args()

    checkpoint = load_checkpoint(args.model)
    keys = list(checkpoint["state_dict"].keys())
    checkpoint_mapping = InferenceEngine._mapping_from_class_names(
        InferenceEngine._normalize_checkpoint_class_names(checkpoint["class_names"])
    )
    file_mapping = load_label_mapping(args.labels)

    print(f"model_path={os.path.abspath(args.model)}")
    print(f"label_path={os.path.abspath(args.labels)}")
    print(f"source_format={checkpoint['source_format']}")
    print(f"architecture={checkpoint['architecture']}")
    print(f"num_state_keys={len(keys)}")
    print(f"sample_state_keys={keys[:8]}")
    print(f"checkpoint_class_names={checkpoint['class_names']}")
    print(f"checkpoint_num_classes={checkpoint['num_classes']}")
    print(f"checkpoint_mapping={checkpoint_mapping}")
    print(f"label_file_mapping={file_mapping}")

    try:
        engine = InferenceEngine()
        print(f"runtime_model={engine.liveness_model_name}")
        print(f"runtime_source={engine.liveness_checkpoint_meta['source_format']}")
        print(f"runtime_labels={engine.label_mapping}")
        print("status=PASS")
    except Exception as exc:
        print(f"status=FAIL ({exc})")
        raise


if __name__ == "__main__":
    main()
