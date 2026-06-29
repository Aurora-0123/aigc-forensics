"""
NFA-ViT Local Tampering Detector - Final Version

Optimized configuration for detecting local AI tampering.

Detection Principle:

This detector uses patch-wise noise inconsistency analysis. The core assumption is
that locally tampered regions (e.g., AI-generated modifications) exhibit different
noise patterns compared to authentic natural image regions.

The detection process:
1. Divide the image into overlapping patches (e.g., 128x128 with 50% overlap)
2. Extract noise map for each patch using DnCNN noise extractor
3. Calculate noise standard deviation for each patch
4. Identify anomalous patches (noise too high or too low compared to normal)
5. If anomalous patches exceed min_ratio threshold, classify as tampered

Model Used:

- DnCNN (Denoising CNN): Noise extraction network
  - Input: RGB image (3 channels)
  - Output: Noise map (1 channel)
  - Architecture: 17-layer CNN with residual learning

Required Weight Files:

1. noiseprint.pth - DnCNN pre-trained weights
   Location: ..\pretrained_weights\noiseprint.pth
   Source: BR-Gen repository (NFA-ViT noise extractor)

Optional Parameters:

- threshold_multiplier: How many standard deviations above mean to consider anomaly (default: 1.5)
- min_patch_ratio: Minimum ratio of anomalous patches to trigger tampered detection (default: 0.05)
- patch_size: Size of analysis patches (default: 128)
- stride: Stride between patches (default: 64, 50% overlap)
- bidirectional: Enable both high and low anomaly detection (default: True)

Usage:
    python detector.py <image_path>
    python detector.py <image_path> --visualize
    python detector.py <image_path> --threshold 2.0 --min-ratio 0.10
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
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util

spec = importlib.util.spec_from_file_location("DnCNN",
    os.path.join(os.path.dirname(__file__), "model_zoo", "nfa_vit", "DnCNN.py"))
DnCNN_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(DnCNN_module)
DnCNN = DnCNN_module.DnCNN


class LocalTamperingDetector:
    """
    Local AI Tampering Detector based on patch-wise noise analysis.
    
    Detects local modifications in natural images using noise inconsistency.
    """
    
    # Best validated configuration
    DEFAULT_THRESHOLD = 1.5
    DEFAULT_MIN_RATIO = 0.05
    
    def __init__(self, noiseprint_path=None, device='cpu',
                 threshold_multiplier=None, min_patch_ratio=None,
                 patch_size=128, stride=64, bidirectional=True):
        """
        Initialize detector with validated configuration.
        
        Args:
            noiseprint_path: Path to noiseprint.pth weights
            device: 'cuda' or 'cpu'
            threshold_multiplier: Anomaly threshold (default: 1.5)
            min_patch_ratio: Minimum anomalous patch ratio (default: 0.05)
            patch_size: Size of analysis patches (default: 128)
            stride: Stride between patches (default: 64)
            bidirectional: Enable both high and low anomaly detection (default: True)
        """
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.patch_size = patch_size
        self.stride = stride
        self.threshold_multiplier = threshold_multiplier or self.DEFAULT_THRESHOLD
        self.min_patch_ratio = min_patch_ratio or self.DEFAULT_MIN_RATIO
        self.bidirectional = bidirectional
        

        print("NFA-ViT Local Tampering Detector")

        print(f"Device: {self.device}")
        print(f"Patch size: {patch_size}x{patch_size}")
        print(f"Stride: {stride} ({stride/patch_size*100:.0f}% overlap)")
        print(f"Threshold: {self.threshold_multiplier}")
        print(f"Min ratio: {self.min_patch_ratio}")
        print(f"Bidirectional: {self.bidirectional}")
        
        # Load noise extractor
        self.noise_extractor = DnCNN(
            nplanes_in=3, nplanes_out=1, features=64, kernel=3,
            depth=17, activation='relu', lastact='linear', residual=True, bn=True
        )
        
        if noiseprint_path and os.path.exists(noiseprint_path):
            self.noise_extractor.layers.load_state_dict(
                torch.load(noiseprint_path, weights_only=False, map_location=self.device),
                strict=True
            )
            print(f"Loaded weights: {os.path.basename(noiseprint_path)}")
        else:
            print("WARNING: No weights loaded!")
        
        self.noise_extractor.to(self.device)
        self.noise_extractor.eval()
        self.noise_extractor.requires_grad_(False)
        print("=" * 60)
    
    def preprocess(self, image_path, size=512):
        """Load and preprocess image."""
        img = Image.open(image_path).convert('RGB')
        original_size = img.size
        img_resized = img.resize((size, size), Image.LANCZOS)
        img_np = np.array(img_resized).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_normalized = (img_np - mean) / std
        tensor = torch.from_numpy(img_normalized.transpose(2, 0, 1)).unsqueeze(0).float()
        return tensor, img, img_resized, original_size
    
    def extract_patches(self, image_tensor):
        """Extract overlapping patches."""
        B, C, H, W = image_tensor.shape
        patch_list = []
        positions = []
        for y in range(0, H - self.patch_size + 1, self.stride):
            for x in range(0, W - self.patch_size + 1, self.stride):
                patch = image_tensor[:, :, y:y+self.patch_size, x:x+self.patch_size]
                patch_list.append(patch)
                positions.append((y, x))
        return torch.cat(patch_list, dim=0), positions
    
    def analyze(self, image_path):
        """
        Analyze image for local tampering.
        
        Returns:
            dict: Detection results with keys:
                - is_tampered: bool
                - confidence: float (0-1)
                - tampered_regions: list of (y, x, score) tuples
                - heatmap: numpy array of anomaly scores
                - anomaly_ratio: float
        """
        print(f"\nAnalyzing: {os.path.basename(image_path)}")
        
        # Preprocess
        img_tensor, original_img, img_resized, original_size = self.preprocess(image_path)
        img_tensor = img_tensor.to(self.device)
        
        # Extract patches
        patches, positions = self.extract_patches(img_tensor)
        patches = patches.to(self.device)
        
        print(f"  Analyzing {len(patches)} patches...")
        
        # Compute noise features for each patch
        patch_scores = []
        with torch.no_grad():
            for patch in patches:
                noise = self.noise_extractor(patch.unsqueeze(0))
                noise_np = noise.squeeze().cpu().numpy()
                patch_scores.append(np.std(noise_np))
        
        # Calculate anomaly thresholds
        mean_score = np.mean(patch_scores)
        std_score = np.std(patch_scores)
        upper_threshold = mean_score + self.threshold_multiplier * std_score
        lower_threshold = mean_score - self.threshold_multiplier * std_score
        
        # Identify anomalous patches
        anomalous_patches = []
        high_anomalies = 0
        low_anomalies = 0
        
        for i, (score, (y, x)) in enumerate(zip(patch_scores, positions)):
            if score > upper_threshold:
                anomalous_patches.append({
                    'index': i,
                    'position': (y, x),
                    'score': float(score),
                    'type': 'high'
                })
                high_anomalies += 1
            elif self.bidirectional and score < lower_threshold:
                # Also detect low anomalies if bidirectional mode is on
                anomalous_patches.append({
                    'index': i,
                    'position': (y, x),
                    'score': float(score),
                    'type': 'low'
                })
                low_anomalies += 1
        
        anomalous_count = len(anomalous_patches)
        total_patches = patches.shape[0] if hasattr(patches, 'shape') else len(patches)
        anomalous_ratio = anomalous_count / total_patches if total_patches > 0 else 0
        
        # Determine if tampered
        is_tampered = (anomalous_count > 0) and (anomalous_ratio >= self.min_patch_ratio)
        
        # Build heatmap
        H, W = 512, 512
        heatmap = np.zeros((H, W))
        count_map = np.zeros((H, W))
        
        for (y, x), score in zip(positions, patch_scores):
            normalized_score = (score - min(patch_scores)) / (max(patch_scores) - min(patch_scores)) if max(patch_scores) > min(patch_scores) else 0
            heatmap[y:y+self.patch_size, x:x+self.patch_size] += normalized_score
            count_map[y:y+self.patch_size, x:x+self.patch_size] += 1
        
        count_map[count_map == 0] = 1
        heatmap = heatmap / count_map
        
        # Calculate confidence
        max_score = max(patch_scores) if patch_scores else 0
        min_score = min(patch_scores) if patch_scores else 0
        confidence = (max_score - min_score) / (max_score + 1e-8) if max_score > 0 else 0
        
        result = {
            'is_tampered': bool(is_tampered),
            'confidence': float(confidence),
            'anomalous_ratio': float(anomalous_ratio),
            'anomalous_count': anomalous_count,
            'high_anomalies': high_anomalies,
            'low_anomalies': low_anomalies,
            'total_patches': total_patches,
            'tampered_regions': anomalous_patches,
            'heatmap': heatmap,
            'upper_threshold': float(upper_threshold),
            'lower_threshold': float(lower_threshold),
            'mean_score': float(mean_score),
            'std_score': float(std_score)
        }
        
        return result, original_img, img_resized
    
    def visualize(self, image_path, result, original_img, img_resized, save_path=None):
        """Create visualization of detection results."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # Original image
        axes[0, 0].imshow(original_img)
        axes[0, 0].set_title('Original Image', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')
        
        # Resized image with tampered regions
        img_np = np.array(img_resized)
        axes[0, 1].imshow(img_np)
        
        # Draw rectangles around tampered patches
        for region in result['tampered_regions']:
            y, x = region['position']
            # High anomalies in red, low anomalies in blue
            if region.get('type') == 'low':
                edgecolor = 'blue'
                facecolor = 'blue'
            else:
                edgecolor = 'red'
                facecolor = 'red'
            
            rect = patches.Rectangle((x, y), self.patch_size, self.patch_size,
                                    linewidth=2, edgecolor=edgecolor, facecolor='none')
            axes[0, 1].add_patch(rect)
            axes[0, 1].text(x+5, y+20, f"{region['score']:.2f}",
                           color='white', fontsize=8, weight='bold',
                           bbox=dict(boxstyle='round', facecolor=facecolor, alpha=0.7))
        
        status = "TAMPERED" if result['is_tampered'] else "AUTHENTIC"
        color = 'red' if result['is_tampered'] else 'green'
        axes[0, 1].set_title(f'Detected Regions: {status}', fontsize=12, fontweight='bold', color=color)
        axes[0, 1].axis('off')
        
        # Heatmap
        heatmap = result['heatmap']
        im = axes[1, 0].imshow(heatmap, cmap='jet', vmin=0, vmax=1)
        axes[1, 0].set_title('Anomaly Heatmap', fontsize=12, fontweight='bold')
        axes[1, 0].axis('off')
        plt.colorbar(im, ax=axes[1, 0], fraction=0.046)
        
        # Overlay
        axes[1, 1].imshow(img_np)
        axes[1, 1].imshow(heatmap, cmap='jet', alpha=0.5)
        axes[1, 1].set_title('Overlay', fontsize=12, fontweight='bold')
        axes[1, 1].axis('off')
        
        # Main title
        fig.suptitle(f"Detection Result: {status}\n"
                    f"Confidence: {result['confidence']:.2%} | "
                    f"Anomalous: {result['anomalous_count']}/{result['total_patches']} "
                    f"({result['anomalous_ratio']:.1%})\n"
                    f"High: {result['high_anomalies']} (red) | Low: {result['low_anomalies']} (blue)",
                    fontsize=14, fontweight='bold', color=color)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved: {save_path}")
        else:
            plt.show()
        
        plt.close()


def main():
    """Main function for command-line usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description='NFA-ViT Local Tampering Detector')
    parser.add_argument('image', help='Path to image to analyze')
    parser.add_argument('--noiseprint', default=r"..\pretrained_weights\noiseprint.pth",
                       help='Path to noiseprint.pth')
    parser.add_argument('--threshold', type=float, default=1.5,
                       help='Threshold multiplier (default: 1.5)')
    parser.add_argument('--min-ratio', type=float, default=0.05,
                       help='Minimum anomalous patch ratio (default: 0.05)')
    parser.add_argument('--no-bidirectional', action='store_true',
                       help='Disable bidirectional detection (only detect high anomalies)')
    parser.add_argument('--visualize', action='store_true',
                       help='Generate visualization')
    parser.add_argument('--output', default=None,
                       help='Output path for visualization')
    args = parser.parse_args()
    
    if not os.path.exists(args.image):
        print(f"Error: Image not found: {args.image}")
        return 1
    
    # Create detector with validated configuration
    detector = LocalTamperingDetector(
        noiseprint_path=args.noiseprint,
        device='cpu',
        threshold_multiplier=args.threshold,
        min_patch_ratio=args.min_ratio,
        bidirectional=not args.no_bidirectional
    )
    
    # Analyze image
    result, original_img, img_resized = detector.analyze(args.image)
    
    # Print results

    print("DETECTION RESULT")

    print(f"Status: {'TAMPERED' if result['is_tampered'] else 'AUTHENTIC'}")
    print(f"Confidence: {result['confidence']:.2%}")
    print(f"Anomalous patches: {result['anomalous_count']}/{result['total_patches']}")
    print(f"  - High anomalies (noise↑): {result['high_anomalies']} (red)")
    print(f"  - Low anomalies (noise↓): {result['low_anomalies']} (blue)")
    print(f"Anomalous ratio: {result['anomalous_ratio']:.2%}")
    print(f"Upper threshold: {result['upper_threshold']:.6f}")
    print(f"Lower threshold: {result['lower_threshold']:.6f}")

    
    if result['tampered_regions']:
        print("\nTop anomalous regions:")
        for i, region in enumerate(result['tampered_regions'][:5]):
            y, x = region['position']
            anomaly_type = region.get('type', 'high')
            print(f"  Region {i+1}: Position ({y}, {x}), Score: {region['score']:.6f}, Type: {anomaly_type}")
    
    # Generate visualization if requested
    if args.visualize or args.output:
        output_path = args.output or 'detection_result.jpg'
        detector.visualize(args.image, result, original_img, img_resized, output_path)
    
    return 0 if result['is_tampered'] else 0


if __name__ == "__main__":
    sys.exit(main())