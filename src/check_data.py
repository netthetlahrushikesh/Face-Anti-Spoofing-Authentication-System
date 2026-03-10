import os
import argparse

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(BASE_DIR, "dataset", "LCC_FASD")


def main(base):
    for split in ["LCC_FASD_training", "LCC_FASD_development", "LCC_FASD_evaluation"]:
        real_path = os.path.join(base, split, "real")
        spoof_path = os.path.join(base, split, "spoof")
        real_count = len(os.listdir(real_path)) if os.path.exists(real_path) else 0
        spoof_count = len(os.listdir(spoof_path)) if os.path.exists(spoof_path) else 0
        total = real_count + spoof_count
        print(f"{split}:")
        print(f"  Real:  {real_count} ({real_count/total*100:.1f}%)" if total > 0 else "  Real: 0")
        print(f"  Spoof: {spoof_count} ({spoof_count/total*100:.1f}%)" if total > 0 else "  Spoof: 0")
        print(f"  Total: {total}")
        print()

    # Check a sample image
    from PIL import Image
    sample_dir = os.path.join(base, "LCC_FASD_training", "real")
    if os.path.exists(sample_dir):
        files = os.listdir(sample_dir)
        if files:
            img = Image.open(os.path.join(sample_dir, files[0]))
            print(f"Sample image: {files[0]}")
            print(f"  Size: {img.size}")
            print(f"  Mode: {img.mode}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect the raw LCC_FASD split counts.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Path to the raw LCC_FASD dataset.")
    args = parser.parse_args()

    main(args.data_dir)
