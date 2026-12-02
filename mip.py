"""
Complete Training Script for Enhanced YOLOv3-MobileNetV2-TCL
Fixed label validation - handles both integer and float class IDs
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO
import os
import yaml
import warnings
import gc
import psutil
from collections import Counter
import glob
import re

warnings.filterwarnings('ignore')

# ==================== Memory Optimization for E: Drive ====================
os.environ['TMPDIR'] = 'E:/temp'
os.environ['TEMP'] = 'E:/temp'
os.environ['TMP'] = 'E:/temp'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:64'
os.environ['PYTORCH_NO_CUDA_MEMORY_CACHING'] = '1'
os.environ['TORCH_HOME'] = 'E:/temp/torch_cache'
os.environ['XDG_CACHE_HOME'] = 'E:/temp/xdg_cache'

os.makedirs('E:/temp', exist_ok=True)
os.makedirs('E:/temp/torch_cache', exist_ok=True)
os.makedirs('E:/temp/xdg_cache', exist_ok=True)
os.makedirs('E:/runs/yolov3_mobilenetv2_tcl', exist_ok=True)

os.environ['OMP_NUM_THREADS'] = '4'
os.environ['MKL_NUM_THREADS'] = '4'
os.environ['NUMEXPR_NUM_THREADS'] = '4'

# ==================== Class Mapping ====================
CLASS_NAMES = ['uninfected', 'rings', 'trophozoites', 'schizonts', 'gametocytes', 'leukocytes']
NUM_CLASSES = 6


# ==================== Fix Augmented Labels ====================

def fix_augmented_labels(dataset_path):
    """
    Fix augmented labels that have float class IDs (0.0 instead of 0)
    """
    augmented_label_dir = os.path.join(dataset_path, 'train_augmented', 'labels')
    
    if not os.path.exists(augmented_label_dir):
        print(f"⚠️ Augmented labels directory not found: {augmented_label_dir}")
        return
    
    print("="*60)
    print("FIXING AUGMENTED LABELS")
    print("="*60)
    
    fixed_count = 0
    error_count = 0
    
    for label_file in glob.glob(os.path.join(augmented_label_dir, '*.txt')):
        try:
            with open(label_file, 'r') as f:
                lines = f.readlines()
            
            fixed_lines = []
            needs_fix = False
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split()
                if len(parts) >= 5:
                    # Check if class ID is float (like 0.0, 1.0, etc.)
                    try:
                        class_val = float(parts[0])
                        if class_val.is_integer():
                            # Convert float to int
                            class_id = int(class_val)
                            if 0 <= class_id < NUM_CLASSES:
                                # Rewrite line with integer class ID
                                new_line = f"{class_id} {parts[1]} {parts[2]} {parts[3]} {parts[4]}\n"
                                fixed_lines.append(new_line)
                                if parts[0] != str(class_id):
                                    needs_fix = True
                            else:
                                # Invalid class ID, skip this line
                                print(f"  ⚠️ Invalid class ID {class_id} in {os.path.basename(label_file)}")
                                error_count += 1
                                continue
                        else:
                            # Non-integer float - invalid
                            print(f"  ⚠️ Non-integer class ID {parts[0]} in {os.path.basename(label_file)}")
                            error_count += 1
                            continue
                    except ValueError:
                        # Already integer or other issue
                        fixed_lines.append(line + '\n')
                else:
                    print(f"  ⚠️ Invalid format in {os.path.basename(label_file)}")
                    error_count += 1
                    continue
            
            if needs_fix and fixed_lines:
                with open(label_file, 'w') as f:
                    f.writelines(fixed_lines)
                fixed_count += 1
                
        except Exception as e:
            print(f"  ❌ Error processing {os.path.basename(label_file)}: {e}")
            error_count += 1
    
    print(f"\n✅ Fixed {fixed_count} label files")
    if error_count > 0:
        print(f"⚠️ {error_count} files had errors that need manual inspection")
    
    return fixed_count, error_count


# ==================== Validate Labels ====================

def validate_labels(dataset_path):
    """
    Validate that all label files have valid class IDs (0-5)
    """
    print("="*60)
    print("VALIDATING LABELS ACROSS DATASETS")
    print("="*60)
    
    splits = {
        'train_augmented': os.path.join(dataset_path, 'train_augmented', 'labels'),
        'val': os.path.join(dataset_path, 'val', 'labels'),
        'test': os.path.join(dataset_path, 'test', 'labels')
    }
    
    # Also check original train if exists
    train_labels = os.path.join(dataset_path, 'train', 'labels')
    if os.path.exists(train_labels):
        splits['train'] = train_labels
    
    summary = {}
    all_valid = True
    
    for split_name, label_dir in splits.items():
        if not os.path.exists(label_dir):
            print(f"⚠️ {split_name} labels directory not found: {label_dir}")
            continue
        
        label_files = glob.glob(os.path.join(label_dir, '*.txt'))
        if not label_files:
            print(f"⚠️ No label files found in {split_name}")
            continue
        
        print(f"\n📁 {split_name}: {len(label_files)} label files")
        
        class_counts = Counter()
        invalid_files = []
        valid_count = 0
        
        for label_file in label_files:
            try:
                with open(label_file, 'r') as f:
                    lines = f.readlines()
                    valid_file = True
                    
                    for line in lines:
                        line = line.strip()
                        if not line:
                            continue
                        
                        parts = line.split()
                        if len(parts) >= 5:
                            try:
                                # Try as float first (handles 0.0, 1.0, etc.)
                                class_val = float(parts[0])
                                if class_val.is_integer():
                                    class_id = int(class_val)
                                    if 0 <= class_id < NUM_CLASSES:
                                        class_counts[class_id] += 1
                                    else:
                                        valid_file = False
                                        print(f"  ⚠️ Invalid class ID {class_id} in {os.path.basename(label_file)}")
                                        break
                                else:
                                    valid_file = False
                                    print(f"  ⚠️ Non-integer class ID {parts[0]} in {os.path.basename(label_file)}")
                                    break
                            except ValueError:
                                # Try as int
                                try:
                                    class_id = int(parts[0])
                                    if 0 <= class_id < NUM_CLASSES:
                                        class_counts[class_id] += 1
                                    else:
                                        valid_file = False
                                        print(f"  ⚠️ Invalid class ID {class_id} in {os.path.basename(label_file)}")
                                        break
                                except:
                                    valid_file = False
                                    print(f"  ⚠️ Invalid class ID format {parts[0]} in {os.path.basename(label_file)}")
                                    break
                        else:
                            valid_file = False
                            print(f"  ⚠️ Invalid format in {os.path.basename(label_file)}")
                            break
                    
                    if valid_file:
                        valid_count += 1
                    else:
                        invalid_files.append(os.path.basename(label_file))
                        
            except Exception as e:
                print(f"  ⚠️ Error reading {os.path.basename(label_file)}: {e}")
                invalid_files.append(os.path.basename(label_file))
        
        summary[split_name] = {
            'total_files': len(label_files),
            'valid_files': valid_count,
            'invalid_files': len(invalid_files),
            'class_counts': class_counts
        }
        
        print(f"  ✅ Valid files: {valid_count}/{len(label_files)}")
        if invalid_files:
            print(f"  ⚠️ Invalid files: {len(invalid_files)}")
            for f in invalid_files[:5]:
                print(f"    - {f}")
            if len(invalid_files) > 5:
                print(f"    ... and {len(invalid_files)-5} more")
        
        # Print class distribution
        print(f"  Class distribution:")
        for class_id in sorted(class_counts.keys()):
            class_name = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f"Class_{class_id}"
            print(f"    {class_name} (ID {class_id}): {class_counts[class_id]} objects")
    
    return summary


# ==================== MobileNetV2 Backbone ====================

class ConvBNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(ConvBNReLU, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU6(inplace=True)
    
    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=6):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        hidden_dim = int(round(in_channels * expand_ratio))
        self.use_residual = (stride == 1 and in_channels == out_channels)
        
        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNReLU(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0))
        
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
        ])
        
        layers.append(nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))
        
        self.conv = nn.Sequential(*layers)
    
    def forward(self, x):
        if self.use_residual:
            return x + self.conv(x)
        return self.conv(x)


class MobileNetV2Backbone(nn.Module):
    def __init__(self):
        super(MobileNetV2Backbone, self).__init__()
        
        self.initial = ConvBNReLU(3, 32, stride=2)
        
        inverted_residual_config = [
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]
        
        self.stages = nn.ModuleList()
        in_ch = 32
        
        for t, c, n, s in inverted_residual_config:
            for i in range(n):
                stride = s if i == 0 else 1
                self.stages.append(InvertedResidual(in_ch, c, stride, t))
                in_ch = c
    
    def forward(self, x):
        x = self.initial(x)
        
        p3, p4, p5 = None, None, None
        
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i == 3:
                p3 = x
            elif i == 9:
                p4 = x
            elif i == 13:
                p5 = x
        
        return [p3, p4, p5]


# ==================== Texture-aware Convolution Layer (TCL) ====================

class TextureAwareConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(TextureAwareConvLayer, self).__init__()
        
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        
        self.texture_encoder = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 2, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels // 2, out_channels, kernel_size=3, padding=1)
        )
        
        self.color_encoder = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels // 4, out_channels, kernel_size=3, padding=1)
        )
        
        self.multi_scale = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, dilation=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
        )
        
        self.fusion_weight = nn.Parameter(torch.ones(3) / 3)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        main_features = self.conv(x)
        texture_features = self.texture_encoder(x)
        color_features = self.color_encoder(x)
        
        refined = self.multi_scale(main_features + texture_features + color_features)
        
        fused = (self.fusion_weight[0] * main_features + 
                 self.fusion_weight[1] * texture_features + 
                 self.fusion_weight[2] * color_features)
        
        return self.relu(self.bn(fused + refined))


# ==================== Attention Fusion ====================

class AttentionFusion(nn.Module):
    def __init__(self, channels):
        super(AttentionFusion, self).__init__()
        
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 16, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 16, channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )
        
        self.fusion = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        ca = self.channel_attention(x)
        x_ca = x * ca
        
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_input = torch.cat([avg_out, max_out], dim=1)
        sa = self.spatial_attention(spatial_input)
        x_sa = x * sa
        
        combined = x_ca + x_sa + x
        return self.fusion(combined)


# ==================== Lateral Convolution ====================

class LateralConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(LateralConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        
    def forward(self, x):
        return self.conv(x)


# ==================== Complete Model ====================

class EnhancedYOLOv3MobileNetV2TCL:
    def __init__(self, num_classes, pretrained_path='yolov3u.pt'):
        self.num_classes = num_classes
        self.class_names = CLASS_NAMES
        
        self.device = self._get_optimal_device()
        print(f"Using device: {self.device}")
        
        if self.device.type == 'cuda':
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"GPU Memory: {gpu_memory:.2f} GB")
        
        try:
            self.model = YOLO(pretrained_path)
            self._modify_architecture()
        except Exception as e:
            print(f"Error loading model: {e}")
            try:
                self.model = YOLO('yolov8n.pt')
                self._modify_architecture()
            except:
                self.model = YOLO('yolov8n.yaml')
                self._modify_architecture()
    
    def _get_optimal_device(self):
        if torch.cuda.is_available():
            try:
                total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                if total_memory >= 3.5:
                    return torch.device('cuda')
                else:
                    return torch.device('cpu')
            except:
                return torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        return torch.device('cpu')
    
    def _modify_architecture(self):
        model = self.model.model
        model.nc = self.num_classes
        model.names = self.class_names
        
        device = self.device
        
        p3_in = 64
        p4_in = 128
        p5_in = 256
        
        model.backbone = MobileNetV2Backbone().to(device)
        
        model.lat_conv3 = LateralConv(p3_in, 128).to(device)
        model.lat_conv4 = LateralConv(p4_in, 128).to(device)
        model.lat_conv5 = LateralConv(p5_in, 128).to(device)
        
        reduced_channels = 128 if device.type == 'cuda' else 64
        model.tcl_3 = TextureAwareConvLayer(128, reduced_channels).to(device)
        model.tcl_4 = TextureAwareConvLayer(128, reduced_channels).to(device)
        model.tcl_5 = TextureAwareConvLayer(128, reduced_channels).to(device)
        
        model.attention_fusion = AttentionFusion(reduced_channels).to(device)
        
        model.proj_3 = LateralConv(reduced_channels, p3_in).to(device)
        model.proj_4 = LateralConv(reduced_channels, p4_in).to(device)
        model.proj_5 = LateralConv(reduced_channels, p5_in).to(device)
        
        def custom_forward(x):
            p3, p4, p5 = model.backbone(x)
            
            p3 = model.lat_conv3(p3)
            p4 = model.lat_conv4(p4)
            p5 = model.lat_conv5(p5)
            
            p3 = model.tcl_3(p3)
            p4 = model.tcl_4(p4)
            p5 = model.tcl_5(p5)
            
            p3 = model.attention_fusion(p3)
            p4 = model.attention_fusion(p4)
            p5 = model.attention_fusion(p5)
            
            p3 = model.proj_3(p3)
            p4 = model.proj_4(p4)
            p5 = model.proj_5(p5)
            
            for i, m in enumerate(model.model):
                if hasattr(m, 'm') and hasattr(m, 'na'):
                    return m([p3, p4, p5])
            
            return [p3, p4, p5]
        
        model.forward = custom_forward
        model.to(device)
    
    def cleanup_memory(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        gc.collect()
    
    def train(self, data_yaml, epochs=50, batch_size=16, imgsz=224, lr=1e-4, patience=10):
        print("\n" + "="*60)
        print("Training Configuration")
        print("="*60)
        print(f"Device: {self.device}")
        print(f"Batch Size: {batch_size}")
        print(f"Image Size: {imgsz}x{imgsz}")
        print(f"Epochs: {epochs}")
        print(f"Early Stopping Patience: {patience}")
        print(f"Learning Rate: {lr}")
        print(f"Optimizer: Adam")
        print("="*60)
        
        self.cleanup_memory()
        
        train_args = {
            'data': data_yaml,
            'epochs': epochs,
            'batch': batch_size,
            'imgsz': imgsz,
            'optimizer': 'Adam',
            'lr0': lr,
            'momentum': 0.937,
            'weight_decay': 0.0005,
            'device': '0' if self.device.type == 'cuda' else 'cpu',
            'verbose': True,
            'augment': True,
            'patience': patience,
            'project': 'E:/runs/yolov3_mobilenetv2_tcl',
            'name': 'train',
            'exist_ok': True,
            'workers': 0 if self.device.type == 'cuda' else 4,
            'rect': False,
            'cache': False,
            'amp': False,
            'half': False,
            'save_dir': 'E:/runs/yolov3_mobilenetv2_tcl',
        }
        
        try:
            self.model.train(**train_args)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print("\n⚠️ Out of memory! Switching to CPU mode...")
                self.cleanup_memory()
                self.device = torch.device('cpu')
                self.model.model.to(self.device)
                train_args['device'] = 'cpu'
                train_args['workers'] = 4
                self.model.train(**train_args)
            else:
                raise e
        
        self.cleanup_memory()
    
    def validate(self, data_yaml):
        self.cleanup_memory()
        return self.model.val(data=data_yaml)
    
    def test(self, data_yaml):
        self.cleanup_memory()
        return self.model.val(data=data_yaml)


# ==================== Create Dataset YAML ====================

def create_dataset_yaml(dataset_path, train_dir, val_dir, test_dir):
    """Create dataset YAML file"""
    
    for dir_path, name in [(train_dir, 'Train'), (val_dir, 'Val'), (test_dir, 'Test')]:
        if os.path.exists(dir_path):
            images_dir = os.path.join(dir_path, 'images')
            labels_dir = os.path.join(dir_path, 'labels')
            if os.path.exists(images_dir):
                img_count = len(os.listdir(images_dir))
                label_count = len(os.listdir(labels_dir)) if os.path.exists(labels_dir) else 0
                print(f"  {name}: {img_count} images, {label_count} labels")
    
    yaml_content = {
        'path': os.path.abspath(dataset_path),
        'train': os.path.relpath(train_dir, dataset_path),
        'val': os.path.relpath(val_dir, dataset_path),
        'test': os.path.relpath(test_dir, dataset_path),
        'nc': NUM_CLASSES,
        'names': CLASS_NAMES
    }
    
    yaml_path = os.path.join(dataset_path, 'dataset_train.yaml')
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_content, f, default_flow_style=False)
    
    print(f"\n✅ YAML created: {yaml_path}")
    print(f"   Train: {yaml_content['train']}")
    print(f"   Val: {yaml_content['val']}")
    print(f"   Test: {yaml_content['test']}")
    print(f"   Classes: {CLASS_NAMES}")
    
    return yaml_path


# ==================== Main ====================

def check_system():
    print("="*60)
    print("System Check")
    print("="*60)
    
    import multiprocessing
    cpu_count = multiprocessing.cpu_count()
    print(f"CPU Cores: {cpu_count}")
    
    try:
        memory = psutil.virtual_memory()
        print(f"System RAM: {memory.total / (1024**3):.2f} GB")
        print(f"Available RAM: {memory.available / (1024**3):.2f} GB")
        
        for partition in psutil.disk_partitions():
            if 'E:' in partition.mountpoint:
                usage = psutil.disk_usage(partition.mountpoint)
                print(f"E: drive total: {usage.total / (1024**3):.2f} GB")
                print(f"E: drive free: {usage.free / (1024**3):.2f} GB")
                break
    except:
        print("Could not check system memory details.")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU Memory: {total_memory:.2f} GB")
        torch.cuda.empty_cache()
        print("✅ GPU available for training")
    else:
        print("⚠️ No GPU detected - Using CPU")
    
    print("="*60)


def main():
    check_system()
    
    dataset_path = r"E:\archive (1)\malaria\yolo_dataset"
    
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset not found at: {dataset_path}")
        return
    
    # ==================== FIX AUGMENTED LABELS ====================
    print("\n" + "="*60)
    print("STEP 1: FIXING AUGMENTED LABELS")
    print("="*60)
    fixed_count, error_count = fix_augmented_labels(dataset_path)
    
    if error_count > 0:
        print(f"\n⚠️ {error_count} files had errors. Please check them manually.")
    
    # ==================== VALIDATE LABELS ====================
    print("\n" + "="*60)
    print("STEP 2: VALIDATING LABELS")
    print("="*60)
    label_summary = validate_labels(dataset_path)
    
    # Check for label consistency
    all_good = True
    for split_name, info in label_summary.items():
        if info['invalid_files'] > 0:
            all_good = False
            print(f"❌ {split_name} has {info['invalid_files']} invalid label files!")
    
    if not all_good:
        print("\n⚠️ Some label files have issues. Please fix them before training.")
        print("   Check class IDs: Should be 0-5")
        print(f"   Class mapping: {CLASS_NAMES}")
        return
    
    print("\n✅ All labels validated successfully!")
    
    # ==================== PREPARE TRAINING ====================
    print("\n" + "="*60)
    print("STEP 3: PREPARING TRAINING")
    print("="*60)
    
    # Use existing directories
    train_dir = os.path.join(dataset_path, 'train_augmented')
    if not os.path.exists(train_dir):
        train_dir = os.path.join(dataset_path, 'train')
        print(f"⚠️ train_augmented not found, using train instead")
    
    val_dir = os.path.join(dataset_path, 'val')
    test_dir = os.path.join(dataset_path, 'test')
    
    print(f"Train: {train_dir}")
    print(f"Val: {val_dir}")
    print(f"Test: {test_dir}")
    
    # Create YAML
    yaml_path = create_dataset_yaml(dataset_path, train_dir, val_dir, test_dir)
    
    # ==================== INITIALIZE MODEL ====================
    print("\n" + "="*60)
    print("STEP 4: INITIALIZING MODEL")
    print("="*60)
    
    try:
        model = EnhancedYOLOv3MobileNetV2TCL(num_classes=NUM_CLASSES, pretrained_path='yolov3u.pt')
    except Exception as e:
        print(f"Error: {e}")
        model = EnhancedYOLOv3MobileNetV2TCL(num_classes=NUM_CLASSES, pretrained_path='yolov8n.pt')
    
    # Count images
    train_count = len(os.listdir(os.path.join(train_dir, 'images'))) if os.path.exists(os.path.join(train_dir, 'images')) else 0
    val_count = len(os.listdir(os.path.join(val_dir, 'images'))) if os.path.exists(os.path.join(val_dir, 'images')) else 0
    test_count = len(os.listdir(os.path.join(test_dir, 'images'))) if os.path.exists(os.path.join(test_dir, 'images')) else 0
    
    print(f"\nDataset Summary:")
    print(f"  Training: {train_count} images")
    print(f"  Validation: {val_count} images")
    print(f"  Test: {test_count} images")
    
    # ==================== TRAIN ====================
    print("\n" + "="*60)
    print("STEP 5: TRAINING")
    print("="*60)
    
    batch_size = 16
    imgsz = 224
    epochs = 50
    patience = 10
    lr = 1e-4
    
    try:
        model.train(
            data_yaml=yaml_path,
            epochs=epochs,
            batch_size=batch_size,
            imgsz=imgsz,
            lr=lr,
            patience=patience
        )
    except Exception as e:
        print(f"\n⚠️ Training error: {e}")
        print("Trying with reduced settings...")
        try:
            model.train(
                data_yaml=yaml_path,
                epochs=25,
                batch_size=8,
                imgsz=160,
                lr=lr,
                patience=5
            )
        except Exception as e2:
            print(f"\n❌ Training failed: {e2}")
    
    # ==================== VALIDATE ====================
    print("\n" + "="*60)
    print("STEP 6: VALIDATING ON VALIDATION SET")
    print("="*60)
    try:
        val_results = model.validate(data_yaml=yaml_path)
        print(f"\nValidation Results: {val_results}")
    except Exception as e:
        print(f"Validation error: {e}")
    
    # ==================== TEST ====================
    print("\n" + "="*60)
    print("STEP 7: TESTING ON TEST SET")
    print("="*60)
    try:
        # Create test YAML
        test_yaml_content = {
            'path': os.path.abspath(dataset_path),
            'test': os.path.relpath(test_dir, dataset_path),
            'nc': NUM_CLASSES,
            'names': CLASS_NAMES
        }
        test_yaml_path = os.path.join(dataset_path, 'dataset_test.yaml')
        with open(test_yaml_path, 'w') as f:
            yaml.dump(test_yaml_content, f, default_flow_style=False)
        
        test_results = model.test(data_yaml=test_yaml_path)
        print(f"\nTest Results: {test_results}")
    except Exception as e:
        print(f"Test error: {e}")
    
    # ==================== COMPLETE ====================
    print("\n" + "="*60)
    print("TRAINING COMPLETED!")
    print("="*60)
    print(f"All outputs saved to: E:/runs/yolov3_mobilenetv2_tcl")
    print(f"Temp files saved to: E:/temp")
    print("="*60)


if __name__ == "__main__":
    main()