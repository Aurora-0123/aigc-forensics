"""
Optimized auto parameter search for best detection accuracy.
Uses batch processing, caching, and parallel execution.
"""

import sys
import os

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
lib_path = os.path.join(project_root, 'lib')
if os.path.exists(lib_path) and lib_path not in sys.path:
    sys.path.insert(0, lib_path)

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import warnings
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing as mp
import time
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util

spec = importlib.util.spec_from_file_location("DnCNN",
    os.path.join(os.path.dirname(__file__), "model_zoo", "nfa_vit", "DnCNN.py"))
DnCNN_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(DnCNN_module)
DnCNN = DnCNN_module.DnCNN


class BatchPatchAnalyzer:
    """Optimized analyzer with batch processing and caching."""
    
    def __init__(self, noiseprint_path, device='cpu'):
        self.device = device
        self.noise_extractor = DnCNN(
            nplanes_in=3, nplanes_out=1, features=64, kernel=3,
            depth=17, activation='relu', lastact='linear', residual=True, bn=True
        )
        
        if noiseprint_path and os.path.exists(noiseprint_path):
            self.noise_extractor.layers.load_state_dict(
                torch.load(noiseprint_path, weights_only=False, map_location=device),
                strict=True
            )
        
        self.noise_extractor.to(device)
        self.noise_extractor.eval()
        self.noise_extractor.requires_grad_(False)
        
        # Cache for preprocessed images
        self._image_cache = {}
        # Cache for noise features
        self._noise_cache = {}
    
    def preprocess_image(self, image_path, size=512):
        """Preprocess image with caching."""
        if image_path in self._image_cache:
            return self._image_cache[image_path]
        
        img = Image.open(image_path).convert('RGB')
        img = img.resize((size, size), Image.LANCZOS)
        img_np = np.array(img).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_normalized = (img_np - mean) / std
        tensor = torch.from_numpy(img_normalized.transpose(2, 0, 1)).unsqueeze(0).float()
        
        self._image_cache[image_path] = tensor
        return tensor
    
    def extract_patches(self, image_tensor, patch_size, stride):
        """Extract all patches from image."""
        B, C, H, W = image_tensor.shape
        patches = []
        positions = []
        
        for y in range(0, H - patch_size + 1, stride):
            for x in range(0, W - patch_size + 1, stride):
                patch = image_tensor[:, :, y:y+patch_size, x:x+patch_size]
                patches.append(patch)
                positions.append((y, x))
        
        return torch.cat(patches, dim=0), positions
    
    def analyze_batch(self, image_path, threshold_multiplier, min_patch_ratio, 
                     patch_size=128, stride=64):
        """Analyze image using batch processing."""
        # Get preprocessed image
        tensor = self.preprocess_image(image_path)
        tensor = tensor.to(self.device)
        
        # Extract patches
        patches, _ = self.extract_patches(tensor, patch_size, stride)
        
        # Batch process all patches at once
        batch_size = 64  # Process 64 patches at a time
        all_stds = []
        
        with torch.no_grad():
            for i in range(0, len(patches), batch_size):
                batch = patches[i:i+batch_size]
                # Process entire batch
                noise = self.noise_extractor(batch)
                # Calculate std for each patch in batch
                for j in range(noise.shape[0]):
                    noise_np = noise[j].squeeze().cpu().numpy()
                    all_stds.append(np.std(noise_np))
        
        # Calculate threshold
        mean_std = np.mean(all_stds)
        std_std = np.std(all_stds)
        threshold = mean_std + threshold_multiplier * std_std
        
        # Count anomalous patches
        anomalous_count = sum(1 for s in all_stds if s > threshold)
        anomalous_ratio = anomalous_count / len(all_stds)
        
        is_tampered = (anomalous_count > 0) and (anomalous_ratio >= min_patch_ratio)
        
        return is_tampered
    
    def analyze_image_all_configs(self, image_path, configs):
        """Analyze one image with all configurations efficiently."""
        results = {}
        
        # Preprocess once
        tensor = self.preprocess_image(image_path)
        tensor = tensor.to(self.device)
        
        # Group configs by patch_size and stride
        config_groups = {}
        for config in configs:
            key = (config['patch_size'], config['stride'])
            if key not in config_groups:
                config_groups[key] = []
            config_groups[key].append(config)
        
        # Process each group
        for (patch_size, stride), group_configs in config_groups.items():
            # Extract patches once for this patch_size/stride
            patches, _ = self.extract_patches(tensor, patch_size, stride)
            
            # Batch process
            batch_size = 64
            all_stds = []
            
            with torch.no_grad():
                for i in range(0, len(patches), batch_size):
                    batch = patches[i:i+batch_size]
                    noise = self.noise_extractor(batch)
                    for j in range(noise.shape[0]):
                        noise_np = noise[j].squeeze().cpu().numpy()
                        all_stds.append(np.std(noise_np))
            
            # Evaluate all configs in this group
            mean_std = np.mean(all_stds)
            std_std = np.std(all_stds)
            
            for config in group_configs:
                threshold = mean_std + config['threshold'] * std_std
                anomalous_count = sum(1 for s in all_stds if s > threshold)
                anomalous_ratio = anomalous_count / len(all_stds)
                is_tampered = (anomalous_count > 0) and (anomalous_ratio >= config['min_ratio'])
                
                config_key = (config['threshold'], config['min_ratio'], 
                            config['patch_size'], config['stride'])
                results[config_key] = is_tampered
        
        return results
    
    def clear_cache(self):
        """Clear image cache to free memory."""
        self._image_cache.clear()
        self._noise_cache.clear()


def evaluate_all_configs_fast(image_dir, noiseprint_path, configs):
    """Evaluate all configurations efficiently."""
    analyzer = BatchPatchAnalyzer(noiseprint_path)
    
    # Get all files
    all_files = [f for f in os.listdir(image_dir)
                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    # Separate real and tampered
    real_files = [f for f in all_files 
                  if f.split('.')[0].isalnum() and len(f.split('.')[0]) == 32]
    tampered_files = [f for f in all_files 
                      if not (f.split('.')[0].isalnum() and len(f.split('.')[0]) == 32)]
    
    print(f"Dataset: {len(real_files)} real, {len(tampered_files)} tampered")
    print(f"Configurations to test: {len(configs)}")
    
    # Initialize results counters
    results = {}
    for config in configs:
        key = (config['threshold'], config['min_ratio'], 
               config['patch_size'], config['stride'])
        results[key] = {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0}
    
    # Process real images
    print("\nProcessing real images...")
    for i, f in enumerate(real_files):
        if (i + 1) % 5 == 0:
            print(f"  {i+1}/{len(real_files)}")
        
        image_path = os.path.join(image_dir, f)
        try:
            config_results = analyzer.analyze_image_all_configs(image_path, configs)
            for key, is_tampered in config_results.items():
                if is_tampered:
                    results[key]['fp'] += 1
                else:
                    results[key]['tn'] += 1
        except Exception as e:
            print(f"  Error processing {f}: {e}")
    
    # Process tampered images
    print("\nProcessing tampered images...")
    for i, f in enumerate(tampered_files):
        if (i + 1) % 5 == 0:
            print(f"  {i+1}/{len(tampered_files)}")
        
        image_path = os.path.join(image_dir, f)
        try:
            config_results = analyzer.analyze_image_all_configs(image_path, configs)
            for key, is_tampered in config_results.items():
                if is_tampered:
                    results[key]['tp'] += 1
                else:
                    results[key]['fn'] += 1
        except Exception as e:
            print(f"  Error processing {f}: {e}")
    
    # Calculate metrics
    final_results = []
    for key, counts in results.items():
        tp, fp, tn, fn = counts['tp'], counts['fp'], counts['tn'], counts['fn']
        total = tp + fp + tn + fn
        accuracy = (tp + tn) / total if total > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        final_results.append({
            'threshold': key[0],
            'min_ratio': key[1],
            'patch_size': key[2],
            'stride': key[3],
            'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        })
    
    return final_results


def main():
    image_dir = r"C:\Users\27471\Desktop\tttt"
    noiseprint_path = r"..\pretrained_weights\noiseprint.pth"
    
    print("=" * 80)
    print("OPTIMIZED PARAMETER SEARCH")
    print("=" * 80)
    print(f"Image directory: {image_dir}")
    
    # Define parameter ranges
    configs = []
    for threshold in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        for min_ratio in [0.02, 0.05, 0.08, 0.10, 0.15, 0.20]:
            for patch_size in [64, 128, 256]:
                stride = patch_size // 2
                configs.append({
                    'threshold': threshold,
                    'min_ratio': min_ratio,
                    'patch_size': patch_size,
                    'stride': stride
                })
    
    print(f"Total configurations: {len(configs)}")
    print("=" * 80)
    
    # Run optimized search
    start_time = time.time()
    results = evaluate_all_configs_fast(image_dir, noiseprint_path, configs)
    elapsed = time.time() - start_time
    
    # Sort by accuracy
    results_sorted = sorted(results, key=lambda x: x['accuracy'], reverse=True)
    
    # Print top 10
    print(f"\n{'='*100}")
    print("TOP 10 CONFIGURATIONS (by accuracy)")
    print(f"{'='*100}")
    print(f"{'Rank':<6} {'Thresh':<8} {'Ratio':<8} {'Patch':<8} {'Stride':<8} {'Acc':<8} {'Prec':<8} {'Rec':<8} {'F1':<8}")
    print(f"{'-'*100}")
    
    for i, r in enumerate(results_sorted[:10]):
        print(f"{i+1:<6} {r['threshold']:<8.1f} {r['min_ratio']:<8.2f} {r['patch_size']:<8} {r['stride']:<8} "
              f"{r['accuracy']:<8.3f} {r['precision']:<8.3f} {r['recall']:<8.3f} {r['f1']:<8.3f}")
    print(f"{'='*100}")
    
    # Best config
    best = results_sorted[0]
    print(f"\nBEST CONFIGURATION:")
    print(f"  Threshold: {best['threshold']}")
    print(f"  Min Ratio: {best['min_ratio']}")
    print(f"  Patch Size: {best['patch_size']}")
    print(f"  Stride: {best['stride']}")
    print(f"  Accuracy: {best['accuracy']:.1%}")
    print(f"  Precision: {best['precision']:.1%}")
    print(f"  Recall: {best['recall']:.1%}")
    print(f"  F1 Score: {best['f1']:.3f}")
    print(f"  TP: {best['tp']}, FP: {best['fp']}, TN: {best['tn']}, FN: {best['fn']}")
    
    # Filter configs with accuracy > 80%
    good_configs = [r for r in results_sorted if r['accuracy'] >= 0.8]
    print(f"\nConfigurations with accuracy >= 80%: {len(good_configs)}")
    
    print(f"\nTotal time: {elapsed:.1f} seconds")
    print(f"Time per config: {elapsed/len(configs):.2f} seconds")
    print(f"Time per image: {elapsed/40:.2f} seconds")



if __name__ == "__main__":
    main()