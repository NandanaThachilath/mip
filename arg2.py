"""
Data Augmentation v7 — Conservative + CAPPED at 5,000 images
Fixes:
  1. Conservative transforms (preserves morphology)
  2. Final cap at 5000 images (fits Kaggle 12h session easily)
  3. Rare-class-first sampling during cap
  4. Caps uninfected objects per image to 15 (reduce dominance)

Works with 80/10/10 split (no external test set).
"""

import os
import shutil
import cv2
import numpy as np
import random
import albumentations as A
from tqdm import tqdm
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIG
# ============================================================================

DATASET_PATH = r"E:\archive (1)\malaria"
YOLO_DATASET_DIR = os.path.join(DATASET_PATH, "yolo_dataset")
YOLO_TRAIN_DIR   = os.path.join(YOLO_DATASET_DIR, "train")
AUGMENTED_DIR    = os.path.join(YOLO_DATASET_DIR, "train_augmented")

CLASS_NAMES = ['uninfected', 'ring', 'trophozoite',
               'schizont', 'gametocyte', 'leukocyte']

# Conservative multipliers
CLASS_AUGMENT_MULTIPLIER = {
    0: 1,    # uninfected    — no change
    1: 8,    # ring
    2: 6,    # trophozoite
    3: 12,   # schizont
    4: 12,   # gametocyte
    5: 15,   # leukocyte
}
MAX_AUG_PER_IMAGE = 15

# ============================================================================
# NEW: Final cap on total augmented images
# ============================================================================
FINAL_IMAGE_CAP = 5000       # ← hard limit on final train_augmented size
MAX_UNINFECTED_PER_IMAGE = 15  # ← cap uninfected boxes per label file

RARE_CLASSES = {1, 3, 4, 5}

print("="*80)
print("AUGMENTATION v7 — CONSERVATIVE + CAPPED AT {} IMAGES".format(FINAL_IMAGE_CAP))
print("="*80)
for cid, mult in CLASS_AUGMENT_MULTIPLIER.items():
    tag = " [RARE]" if cid in RARE_CLASSES else ""
    print(f"  {CLASS_NAMES[cid]:<13}: x{mult}{tag}")
print(f"  Final image cap: {FINAL_IMAGE_CAP}")
print(f"  Max uninfected/image: {MAX_UNINFECTED_PER_IMAGE}")
print("="*80)


# ============================================================================
# HELPERS
# ============================================================================

def parse_class_id(raw):
    """Robustly parse class-ID token: '0', '0.0' → int."""
    try:
        val = float(raw)
        if val.is_integer():
            return int(val)
    except (ValueError, TypeError):
        pass
    return None


# ============================================================================
# PIPELINES (unchanged from v6 — conservative)
# ============================================================================

def create_augmentation_pipeline(rare_focus=False):
    if rare_focus:
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(limit=12, p=0.4),
            A.RandomScale(scale_limit=0.08, p=0.4),
            A.RandomBrightnessContrast(brightness_limit=0.08,
                                       contrast_limit=0.08,
                                       p=0.3),
        ], bbox_params=A.BboxParams(
            format='yolo',
            label_fields=['class_labels'],
            min_visibility=0.30,
            min_area=4,
        ))
    else:
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(limit=10, p=0.4),
            A.RandomScale(scale_limit=0.10, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.15,
                                       contrast_limit=0.15,
                                       p=0.5),
            A.HueSaturationValue(hue_shift_limit=6,
                                 sat_shift_limit=12,
                                 val_shift_limit=10,
                                 p=0.4),
        ], bbox_params=A.BboxParams(
            format='yolo',
            label_fields=['class_labels'],
            min_visibility=0.30,
            min_area=4,
        ))


# ============================================================================
# LABEL UTILITIES
# ============================================================================

def count_class_distribution(label_dir):
    counts, total = Counter(), 0
    if not os.path.exists(label_dir):
        return counts, total
    for lf in os.listdir(label_dir):
        if not lf.endswith('.txt'):
            continue
        try:
            with open(os.path.join(label_dir, lf)) as f:
                for line in f:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    cid = parse_class_id(parts[0])
                    if cid is not None:
                        counts[cid] += 1
                        total += 1
        except Exception:
            continue
    return counts, total


def get_image_class_set(label_path):
    classes = set()
    if not os.path.exists(label_path):
        return classes
    try:
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                cid = parse_class_id(parts[0])
                if cid is not None:
                    classes.add(cid)
    except Exception:
        pass
    return classes


def get_aug_count_for_image(class_set):
    if not class_set:
        return 0
    mult = max(CLASS_AUGMENT_MULTIPLIER.get(c, 1) for c in class_set)
    return min(mult, MAX_AUG_PER_IMAGE)


def cap_uninfected_in_label(label_path, max_uninfected=15):
    """Cap the number of uninfected (class 0) objects in a label file."""
    try:
        with open(label_path) as f:
            lines = f.readlines()
        uninfected = []
        others = []
        for line in lines:
            p = line.strip().split()
            if not p:
                continue
            cid = parse_class_id(p[0])
            if cid == 0:
                uninfected.append(line)
            elif cid is not None:
                others.append(line)

        if len(uninfected) > max_uninfected:
            uninfected = random.sample(uninfected, max_uninfected)

        with open(label_path, 'w') as f:
            f.writelines(others + uninfected)
    except Exception:
        pass


# ============================================================================
# AUGMENT ONE IMAGE
# ============================================================================

def apply_augmentations_to_image(image_path, label_path,
                                 output_img_dir, output_label_dir,
                                 num_augmentations=3):
    image = cv2.imread(image_path)
    if image is None:
        return 0
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    bboxes, class_labels = [], []
    try:
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    cid = parse_class_id(parts[0])
                    if cid is None:
                        continue
                    try:
                        x, y, w, h = (float(v) for v in parts[1:])
                    except ValueError:
                        continue
                    if w > 0.001 and h > 0.001:
                        bboxes.append([x, y, w, h])
                        class_labels.append(cid)
    except Exception:
        return 0

    if not bboxes:
        return 0

    has_rare = any(c in RARE_CLASSES for c in class_labels)
    aug = create_augmentation_pipeline(rare_focus=has_rare)

    name = os.path.splitext(os.path.basename(image_path))[0]
    success = 0

    for i in range(num_augmentations):
        try:
            out = aug(image=image_rgb, bboxes=bboxes, class_labels=class_labels)
        except Exception:
            continue
        if len(out['bboxes']) == 0:
            continue

        out_img_path = os.path.join(output_img_dir, f"{name}_aug_{i+1}.jpg")
        out_lbl_path = os.path.join(output_label_dir, f"{name}_aug_{i+1}.txt")

        cv2.imwrite(out_img_path,
                    cv2.cvtColor(out['image'], cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])

        with open(out_lbl_path, 'w') as f:
            for (x, y, w, h), cid in zip(out['bboxes'], out['class_labels']):
                x = max(0.0, min(1.0, x))
                y = max(0.0, min(1.0, y))
                w = max(0.001, min(1.0, w))
                h = max(0.001, min(1.0, h))
                f.write(f"{int(cid)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")

        success += 1

    return success


# ============================================================================
# MAIN DRIVER
# ============================================================================

def per_class_augmentation():
    print("\n" + "="*60)
    print("PER-CLASS AUGMENTATION v7 (TRAIN ONLY)")
    print("="*60)

    if os.path.exists(AUGMENTED_DIR):
        print(f"⚠️  Removing old: {AUGMENTED_DIR}")
        shutil.rmtree(AUGMENTED_DIR)

    out_img = os.path.join(AUGMENTED_DIR, 'images')
    out_lbl = os.path.join(AUGMENTED_DIR, 'labels')
    os.makedirs(out_img, exist_ok=True)
    os.makedirs(out_lbl, exist_ok=True)

    src_img = os.path.join(YOLO_TRAIN_DIR, 'images')
    src_lbl = os.path.join(YOLO_TRAIN_DIR, 'labels')

    if not os.path.isdir(src_img):
        print(f"❌ Not found: {src_img}")
        return

    counts, total = count_class_distribution(src_lbl)
    print(f"\nOriginal TRAIN distribution:")
    print(f"  Total: {total}")
    for cid in sorted(counts.keys()):
        name = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else f"Class_{cid}"
        print(f"  {name:<13}: {counts[cid]}")

    img_files = [f for f in os.listdir(src_img)
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"\nProcessing {len(img_files)} images...")

    # -------------------------------------------------------------------
    # STEP 1: Copy originals + augment
    # -------------------------------------------------------------------
    total_aug = 0
    total_copied = 0
    total_skipped = 0

    for img_file in tqdm(img_files, desc="Augmenting"):
        img_path = os.path.join(src_img, img_file)
        lbl_file = os.path.splitext(img_file)[0] + '.txt'
        lbl_path = os.path.join(src_lbl, lbl_file)
        if not os.path.exists(lbl_path):
            continue

        # Copy original + cap its uninfected
        out_lbl_path = os.path.join(out_lbl, lbl_file)
        out_img_path = os.path.join(out_img, img_file)
        shutil.copy2(img_path, out_img_path)
        shutil.copy2(lbl_path, out_lbl_path)
        cap_uninfected_in_label(out_lbl_path, MAX_UNINFECTED_PER_IMAGE)
        total_copied += 1

        class_set = get_image_class_set(lbl_path)
        n_aug = get_aug_count_for_image(class_set)
        if n_aug <= 1:
            total_skipped += 1
            continue

        made = apply_augmentations_to_image(
            img_path, lbl_path, out_img, out_lbl, num_augmentations=n_aug)
        total_aug += made

    print(f"\n✅ Augmentation done:")
    print(f"   Originals copied:       {total_copied}")
    print(f"   Skipped (uninf-only):   {total_skipped}")
    print(f"   Augmented generated:    {total_aug}")
    print(f"   Raw total:              {total_copied + total_aug}")

    # -------------------------------------------------------------------
    # STEP 2: Cap uninfected in ALL augmented labels
    # -------------------------------------------------------------------
    print(f"\n🔧 Capping uninfected objects (max {MAX_UNINFECTED_PER_IMAGE}/file)...")
    for lf in tqdm(os.listdir(out_lbl), desc="Capping"):
        if lf.endswith('.txt'):
            cap_uninfected_in_label(os.path.join(out_lbl, lf),
                                    MAX_UNINFECTED_PER_IMAGE)

    # -------------------------------------------------------------------
    # STEP 3: Cap total images to FINAL_IMAGE_CAP
    #   - Keep all images with rare classes
    #   - Fill remaining slots with uninfected-only images
    # -------------------------------------------------------------------
    print(f"\n🔧 Capping total images to {FINAL_IMAGE_CAP}...")

    # Categorize
    rare_images, uninfected_images = [], []
    for lf in os.listdir(out_lbl):
        if not lf.endswith('.txt'):
            continue
        classes = get_image_class_set(os.path.join(out_lbl, lf))
        if any(c in RARE_CLASSES for c in classes):
            rare_images.append(lf)
        else:
            uninfected_images.append(lf)

    print(f"   Images with rare classes: {len(rare_images)}")
    print(f"   Uninfected-only images:   {len(uninfected_images)}")

    if len(rare_images) + len(uninfected_images) <= FINAL_IMAGE_CAP:
        print(f"   → Already ≤ {FINAL_IMAGE_CAP}, no capping needed")
    else:
        # Keep all rare-class images
        keep_labels = list(rare_images)

        # Fill remaining slots with random uninfected-only images
        slots_left = FINAL_IMAGE_CAP - len(keep_labels)
        random.seed(42)
        if slots_left > 0 and uninfected_images:
            keep_labels += random.sample(
                uninfected_images, min(slots_left, len(uninfected_images))
            )

        # Delete everything else
        all_labels = set(os.listdir(out_lbl))
        to_delete = all_labels - set(keep_labels)
        for lf in tqdm(to_delete, desc="Deleting excess"):
            if not lf.endswith('.txt'):
                continue
            try:
                os.remove(os.path.join(out_lbl, lf))
                # Corresponding image
                base = os.path.splitext(lf)[0]
                for ext in ['.jpg', '.jpeg', '.png']:
                    img_p = os.path.join(out_img, base + ext)
                    if os.path.exists(img_p):
                        os.remove(img_p)
            except Exception:
                pass

        print(f"   → Capped to {len(keep_labels)} images")

    # -------------------------------------------------------------------
    # Final distribution
    # -------------------------------------------------------------------
    out_counts, out_total = count_class_distribution(out_lbl)
    print(f"\nFinal TRAIN_AUGMENTED distribution:")
    print(f"  Images: {len(os.listdir(out_img))}")
    print(f"  Objects: {out_total}")
    for cid in sorted(out_counts.keys()):
        name = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else f"Class_{cid}"
        print(f"  {name:<13}: {out_counts[cid]}")

    if 0 in out_counts and out_counts[0] > 0:
        print(f"\nImbalance ratio (vs uninfected):")
        for cid in sorted(out_counts.keys()):
            if cid == 0:
                continue
            ratio = out_counts[0] / max(out_counts[cid], 1)
            print(f"   {CLASS_NAMES[cid]:<13}: {ratio:.1f}x rarer")

    print("\n" + "="*80)
    print("✅ AUGMENTATION COMPLETE")
    print("="*80)


if __name__ == "__main__":
    per_class_augmentation()