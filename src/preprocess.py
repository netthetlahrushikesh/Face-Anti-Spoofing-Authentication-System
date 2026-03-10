"""
Step 1: Data Preprocessing (Moderate Augmentation - Option 2)
=============================================================
This script processes the LCC_FASD dataset based on recommended 
research strategy to prevent overfitting:
  1. RESIZE   — All images to 224x224.
  2. AUGMENT  — Apply 4x augmentation (Flip, Rotation, Brightness, Blur, Crop) 
                to REAL class ONLY in the training set.

Expected Training Data:
  Raw Real: 1,223 -> Augmented (4x): ~4,892
  Raw Spoof: 7,076
  Total: ~11,968
"""

import argparse
import os
from PIL import Image, ImageEnhance, ImageFilter
import random
import shutil

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_RAW_DIR = os.path.join(BASE_DIR, "dataset", "LCC_FASD")
DEFAULT_OUT_DIR = os.path.join(BASE_DIR, "dataset", "LCC_FASD_processed")
DEFAULT_IMG_SIZE = 224
RANDOM_SEED = 42

random.seed(RANDOM_SEED)

def resize_image(img, size=DEFAULT_IMG_SIZE):
    return img.resize((size, size), Image.LANCZOS)

def augment_image_4x(img):
    """Generate 3 additional augmented versions to achieve 4x total."""
    augmented = []
    
    # 1. Flip
    flipped = img.transpose(Image.FLIP_LEFT_RIGHT)
    augmented.append(flipped)
    
    # 2. Random slight rotation (-10 to 10 deg)
    angle = random.uniform(-10, 10)
    rotated = img.rotate(angle, fillcolor=(0, 0, 0))
    augmented.append(rotated)
    
    # 3. Brightness/Contrast Jitter OR Slight Blur
    choice = random.choice(['brightness', 'blur'])
    if choice == 'brightness':
        factor = random.uniform(0.7, 1.3)
        enhancer = ImageEnhance.Brightness(img)
        augmented.append(enhancer.enhance(factor))
    else:
        augmented.append(img.filter(ImageFilter.GaussianBlur(radius=1)))
        
    return augmented

def preprocess_split(input_dir, output_dir, split_name, image_size, do_augment=False):
    classes = ["real", "spoof"]
    for cls in classes:
        src_path = os.path.join(input_dir, cls)
        dst_path = os.path.join(output_dir, cls)
        os.makedirs(dst_path, exist_ok=True)
        
        if not os.path.exists(src_path):
            continue
            
        files = [f for f in os.listdir(src_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        print(f"  {split_name}/{cls}: Processing {len(files)} source images...")
        
        count = 0
        for fname in files:
            try:
                img = Image.open(os.path.join(src_path, fname)).convert("RGB")
                img_resized = resize_image(img, size=image_size)
                img_resized.save(os.path.join(dst_path, f"{cls}_{count:05d}.png"))
                count += 1
                
                # Apply 4x augmentation to REAL class in training split
                if do_augment and cls == "real":
                    aug_images = augment_image_4x(img_resized)
                    for aug_img in aug_images:
                        aug_img.save(os.path.join(dst_path, f"{cls}_aug_{count:05d}.png"))
                        count += 1
            except Exception as e:
                pass # Skip problematic images
                
        print(f"    Saved {count} total images for {cls}.")

def main(raw_dir, out_dir, image_size):
    print("=" * 60)
    print("LCC_FASD Preprocessing (4x Real Augmentation - Option 2)")
    print("=" * 60)
    print(f"Raw dataset: {raw_dir}")
    print(f"Processed output: {out_dir}")
    
    if os.path.exists(out_dir):
        print("Cleaning up old directory...")
        shutil.rmtree(out_dir)
        
    split_mapping = {
        "LCC_FASD_training": ("train", True),
        "LCC_FASD_development": ("val", False),
        "LCC_FASD_evaluation": ("test", False)
    }
    
    for raw_split, (processed_split, do_augment) in split_mapping.items():
        print(f"\nProcessing: {raw_split} -> {processed_split}")
        input_dir = os.path.join(raw_dir, raw_split)
        output_dir = os.path.join(out_dir, processed_split)
        preprocess_split(input_dir, output_dir, processed_split, image_size, do_augment)
        
    print("\nDONE!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess the LCC_FASD dataset for training.")
    parser.add_argument("--raw-dir", default=DEFAULT_RAW_DIR, help="Path to the raw LCC_FASD dataset directory.")
    parser.add_argument("--output-dir", default=DEFAULT_OUT_DIR, help="Path to write the processed dataset.")
    parser.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE, help="Square image size used for resizing.")
    args = parser.parse_args()

    main(args.raw_dir, args.output_dir, args.img_size)
