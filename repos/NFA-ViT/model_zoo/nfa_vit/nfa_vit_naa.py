"""
NFA-ViT with NAA (Noise-guided Amplification Attention)
=======================================================
Enhanced version with feature amplification mechanism
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_

import sys
sys.path.append('.')

from .DnCNN import DnCNN
from .noisebackbone_segformer_b0 import MixVisionTransformer_b0
from .imagebackbone_segformer_b2 import MixVisionTransformer_b2
from .decoderhead import Multiple


class NFA_ViT_NAA(nn.Module):
    """
    NFA-ViT with Noise-guided Amplification Attention
    
    Key difference from NGA:
    - Adds feature amplification based on noise guidance
    - Amplifies features in high-noise regions
    - Suppresses features in low-noise regions
    """
    
    def __init__(
        self, 
        np_pretrain_weights: str = None,
        seg_b0_pretrain_weights: str = None,
        seg_b2_pretrain_weights: str = None,
        amplification_factor: float = 1.3,
        suppression_factor: float = 0.8,
    ):
        super().__init__()
        
        self.amplification_factor = amplification_factor
        self.suppression_factor = suppression_factor
        
        # Same components as NGA
        self.noise_extractor = DnCNN(
            nplanes_in=3,
            nplanes_out=1,
            features=64,
            kernel=3,
            depth=17,
            activation='relu',
            lastact='linear',
            residual=True,
            bn=True,
        )
        
        self.noise_backbone = MixVisionTransformer_b0(
            in_chans=1, 
            sparse_ratio=0.25
        )
        
        self.image_backbone = MixVisionTransformer_b2(
            in_chans=3, 
            sparse_rate=2
        )
        
        self.cls_decoder = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, 1)
        )
        
        self.seg_decoder = Multiple()
        
        self.seg_loss = nn.BCEWithLogitsLoss()
        self.cls_loss = nn.BCEWithLogitsLoss()
        
        self.apply(self._init_weights)
        
        # Load pretrained weights
        if np_pretrain_weights:
            self.noise_extractor.layers.load_state_dict(
                torch.load(np_pretrain_weights), 
                strict=True
            )
        
        if seg_b0_pretrain_weights:
            weight = torch.load(seg_b0_pretrain_weights)
            if 'patch_embed1.proj.weight' in weight:
                original_weight = weight['patch_embed1.proj.weight']
                new_weight = original_weight.mean(dim=1, keepdim=True)
                weight['patch_embed1.proj.weight'] = new_weight
            self.noise_backbone.load_state_dict(weight, strict=False)
        
        if seg_b2_pretrain_weights:
            weight = torch.load(seg_b2_pretrain_weights)
            self.image_backbone.load_state_dict(weight, strict=False)
        
        # Freeze noise extractor
        self.noise_extractor.requires_grad_(False)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    
    def amplify_features(self, features, noise_guided_masks):
        """
        NAA: Amplify features based on noise guidance
        
        Args:
            features: List of feature maps from image backbone
            noise_guided_masks: List of noise guidance masks
        
        Returns:
            Amplified features
        """
        amplified_features = []
        
        for i, (feat, mask) in enumerate(zip(features, noise_guided_masks)):
            if mask is None:
                amplified_features.append(feat)
                continue
            
            # Resize mask to match feature size
            B, C, H, W = feat.shape
            mask_resized = F.interpolate(
                mask.unsqueeze(1).float(), 
                size=(H, W), 
                mode='bilinear', 
                align_corners=False
            )
            
            # Create amplification map
            # High noise regions (mask > 0.5) -> amplify
            # Low noise regions (mask <= 0.5) -> suppress
            amplification_map = torch.where(
                mask_resized > 0.5,
                torch.tensor(self.amplification_factor, device=feat.device),
                torch.tensor(self.suppression_factor, device=feat.device)
            )
            
            # Apply amplification
            amplified_feat = feat * amplification_map
            
            # Add residual connection to preserve original information
            amplified_feat = amplified_feat + feat * 0.1
            
            amplified_features.append(amplified_feat)
        
        return amplified_features
    
    def forward(self, image, mask, label, *args, **kwargs):
        # Extract noise
        noise = self.noise_extractor(image)
        
        # Get noise features and guidance masks
        noise_features, noise_guided_masks = self.noise_backbone(noise)
        
        # Get image features
        image_features = self.image_backbone(image, noise_guided_masks)
        
        # NAA: Apply feature amplification
        # Note: image_features is a list of tensors
        amplified_features = self.amplify_features(image_features, noise_guided_masks)
        
        # Use amplified features for prediction
        pred_mask = self.seg_decoder(amplified_features)
        pred_mask = F.interpolate(
            pred_mask, 
            size=(image.shape[2], image.shape[3]), 
            mode='bilinear', 
            align_corners=False
        )
        
        pred = self.cls_decoder(amplified_features[-1])
        
        # Calculate losses
        seg_loss = self.seg_loss(pred_mask, mask)
        label = label.unsqueeze(-1).float()
        cls_loss = self.cls_loss(pred, label)
        
        loss = seg_loss + 0.5 * cls_loss
        
        # Apply sigmoid for output
        pred_mask = torch.sigmoid(pred_mask.float())
        pred_label = torch.sigmoid(pred.float()).squeeze()
        
        output_dict = {
            "backward_loss": loss,
            "pred_mask": pred_mask,
            "pred_label": pred_label,
            "visual_loss": {
                "predict_loss": loss,
                'predict_mask_loss': seg_loss,
                'predict_label_loss': cls_loss,
            },
            "visual_image": {
                "pred_mask": pred_mask,
            }
        }
        
        return output_dict
