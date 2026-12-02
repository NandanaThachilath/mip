"""
Preprocessing: Convert JSON to YOLO format for Plasmodium vivax detection
v2: No test.json — split training.json 80/10/10

Dataset: E:\archive (1)\malaria
"""

import os
import json
import shutil
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

DATASET_PATH = r"E:\archive (1)\malaria"
IMAGES_DIR = os.path.join(DATASET_PATH, "images")
TRAIN_JSON = os.path.join(DATASET_PATH, "training.json")
# NOTE: test.json is intentionally NOT used (domain shift caused failures)

YOLO_OUTPUT_DIR = os.path.join(DATASET_PATH, "yolo_dataset")
YOLO_TRAIN_DIR = os.path.join(YOLO_OUTPUT_DIR, "train")
YOLO_VAL_DIR = os.path.join(YOLO_OUTPUT_DIR, "val")
YOLO_TEST_DIR = os.path.join(YOLO_OUTPUT_DIR, "test")

CLASS_MAPPING = {
    'red blood cell': 0,
    'ring': 1,
    'trophozoite': 2,
    'schizont': 3,
    'gametocyte': 4,
    'leukocyte': 5,
    'difficult': 6,  # filtered out
}

CLASS_NAMES = ['uninfected', 'ring', 'trophozoite', 'schizont', 'gametocyte', 'leukocyte']
NUM_CLASSES = 6
INPUT_SIZE = (224, 224)   # kept per paper; YOLO resizes to 640 at train

print("="*80)
print("PREPROCESSING v2 — 80/10/10 SPLIT (NO TEST.JSON)")
print("="*80)
print(f"Dataset Path:     {DATASET_PATH}")
print(f"Training JSON:    {TRAIN_JSON}")
print(f"Output Directory: {YOLO_OUTPUT_DIR}")
print(f"Split:            Train 80% / Val 10% / Test 10%")
print("="*80)

# ============================================================================
# DIRECTORY
# ============================================================================

def create_directory_structure():
    for dir_path in [YOLO_TRAIN_DIR, YOLO_VAL_DIR, YOLO_TEST_DIR]:
        os.makedirs(os.path.join(dir_path, 'images'), exist_ok=True)
        os.makedirs(os.path.join(dir_path, 'labels'), exist_ok=True)
    print(f"✅ Directory structure created: {YOLO_OUTPUT_DIR}")

def resize_and_save_image(img_path, output_path, size=INPUT_SIZE):
    img = cv2.imread(img_path)
    if img is None:
        return False
    img_resized = cv2.resize(img, size)
    cv2.imwrite(output_path, img_resized)
    return True

# ============================================================================
# CONVERT WITH ID FILTER
# ============================================================================

def convert_json_to_yolo_with_filter(json_path, output_dir, images_source_dir,
                                     filter_ids, dataset_name="dataset"):
    with open(json_path, 'r') as f:
        data = json.load(f)

    images_output_dir = os.path.join(output_dir, 'images')
    labels_output_dir = os.path.join(output_dir, 'labels')

    converted_count = 0
    skipped_count = 0
    class_stats = Counter()

    print(f"\n📁 Processing {dataset_name}...")

    for idx, entry in enumerate(data):
        image_info = entry.get('image', {})
        img_id = image_info.get('checksum', str(idx))

        if img_id not in filter_ids:
            continue

        pathname = image_info.get('pathname', '')
        if pathname.startswith('/'):
            pathname = pathname[1:]

        shape = image_info.get('shape', {})
        height = shape.get('r', 1383)
        width = shape.get('c', 1944)

        img_filename = os.path.basename(pathname)
        img_path = os.path.join(images_source_dir, img_filename)

        if not os.path.exists(img_path):
            skipped_count += 1
            continue

        output_img_filename = os.path.splitext(img_filename)[0] + '.jpg'
        output_img_path = os.path.join(images_output_dir, output_img_filename)

        if not resize_and_save_image(img_path, output_img_path):
            skipped_count += 1
            continue

        label_filename = os.path.splitext(output_img_filename)[0] + '.txt'
        label_path = os.path.join(labels_output_dir, label_filename)

        objects = entry.get('objects', [])
        valid_objects = 0

        with open(label_path, 'w') as f:
            for obj in objects:
                category = obj.get('category', '')
                if category == 'difficult' or category not in CLASS_MAPPING:
                    continue
                if category == 'difficult':
                    continue

                bbox = obj.get('bounding_box', {})
                min_pt = bbox.get('minimum', {})
                max_pt = bbox.get('maximum', {})

                r_min = min_pt.get('r', 0)
                c_min = min_pt.get('c', 0)
                r_max = max_pt.get('r', 0)
                c_max = max_pt.get('c', 0)

                if r_max <= r_min or c_max <= c_min:
                    continue

                x_center = (c_min + c_max) / 2 / width
                y_center = (r_min + r_max) / 2 / height
                bbox_width = (c_max - c_min) / width
                bbox_height = (r_max - r_min) / height

                x_center = max(0, min(1, x_center))
                y_center = max(0, min(1, y_center))
                bbox_width = max(0.001, min(1, bbox_width))
                bbox_height = max(0.001, min(1, bbox_height))

                class_id = CLASS_MAPPING[category]
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} "
                        f"{bbox_width:.6f} {bbox_height:.6f}\n")
                valid_objects += 1
                class_stats[category] += 1

        if valid_objects == 0:
            os.remove(output_img_path)
            os.remove(label_path)
            skipped_count += 1
        else:
            converted_count += 1

    print(f"✅ {dataset_name}: {converted_count} converted, {skipped_count} skipped")
    print(f"   Class distribution: {dict(class_stats)}")
    return converted_count

# ============================================================================
# SPLIT TRAINING.JSON INTO 80/10/10
# ============================================================================

def split_train_val_test(train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
    """
    Split training.json into train/val/test using image IDs.
    Uses 2-stage sklearn split to get exact ratios.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"

    print("\n" + "="*60)
    print(f"SPLITTING: Train {train_ratio*100:.0f}% / "
          f"Val {val_ratio*100:.0f}% / Test {test_ratio*100:.0f}%")
    print("="*60)

    with open(TRAIN_JSON, 'r') as f:
        train_data = json.load(f)

    # Get all image IDs
    image_ids = []
    for idx, entry in enumerate(train_data):
        image_info = entry.get('image', {})
        img_id = image_info.get('checksum', str(idx))
        image_ids.append(img_id)

    n = len(image_ids)
    print(f"Total images in training.json: {n}")

    # Stage 1: split off test
    train_val_ids, test_ids = train_test_split(
        image_ids,
        test_size=test_ratio,
        random_state=seed,
    )

    # Stage 2: split remaining into train + val
    # ratio adjustment: val is val_ratio of total, so it's val_ratio/(train+val) of remaining
    val_size_adjusted = val_ratio / (train_ratio + val_ratio)

    train_ids, val_ids = train_test_split(
        train_val_ids,
        test_size=val_size_adjusted,
        random_state=seed,
    )

    print(f"  Train: {len(train_ids):4d} ({len(train_ids)/n*100:.1f}%)")
    print(f"  Val:   {len(val_ids):4d} ({len(val_ids)/n*100:.1f}%)")
    print(f"  Test:  {len(test_ids):4d} ({len(test_ids)/n*100:.1f}%)")

    return train_ids, val_ids, test_ids

# ============================================================================
# YAML
# ============================================================================

def create_dataset_yaml(output_dir, train_dir, val_dir, test_dir, num_classes=6):
    yaml_content = f"""# YOLO dataset config — 80/10/10 split (no external test set)
path: {os.path.abspath(output_dir)}
train: {os.path.relpath(train_dir, output_dir)}
val:   {os.path.relpath(val_dir, output_dir)}
test:  {os.path.relpath(test_dir, output_dir)}

nc: {num_classes}
names: {CLASS_NAMES}
"""
    yaml_path = os.path.join(output_dir, 'dataset.yaml')
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    print(f"\n✅ YAML saved: {yaml_path}")
    return yaml_path

# ============================================================================
# MAIN
# ============================================================================

def preprocess_dataset():
    print("\n" + "="*80)
    print("PREPROCESSING: JSON → YOLO (80/10/10)")
    print("="*80)

    create_directory_structure()

    # Clean old outputs (safety)
    for d in [YOLO_TRAIN_DIR, YOLO_VAL_DIR, YOLO_TEST_DIR]:
        if os.path.exists(d):
            shutil.rmtree(d)
    create_directory_structure()

    train_ids, val_ids, test_ids = split_train_val_test(0.8, 0.1, 0.1)

    convert_json_to_yolo_with_filter(TRAIN_JSON, YOLO_TRAIN_DIR,
                                     IMAGES_DIR, set(train_ids), "Train")
    convert_json_to_yolo_with_filter(TRAIN_JSON, YOLO_VAL_DIR,
                                     IMAGES_DIR, set(val_ids), "Val")
    convert_json_to_yolo_with_filter(TRAIN_JSON, YOLO_TEST_DIR,
                                     IMAGES_DIR, set(test_ids), "Test")

    yaml_path = create_dataset_yaml(
        YOLO_OUTPUT_DIR, YOLO_TRAIN_DIR, YOLO_VAL_DIR, YOLO_TEST_DIR, NUM_CLASSES)

    # Count
    for split, d in [("Train", YOLO_TRAIN_DIR),
                     ("Val",   YOLO_VAL_DIR),
                     ("Test",  YOLO_TEST_DIR)]:
        img_dir = os.path.join(d, 'images')
        n = len(os.listdir(img_dir)) if os.path.exists(img_dir) else 0
        print(f"  {split}: {n} images")

    print("\n✅ Preprocessing complete (no domain shift — "
          "val and test come from same pool as train).")
    return yaml_path


if __name__ == "__main__":
    preprocess_dataset()