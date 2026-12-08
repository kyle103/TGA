import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union, Sequence, List
import math
# FiLM Generator
class FiLMGenerator(nn.Module):
    """
    Feature-wise Linear Modulation Generator: maps text embeddings to
    per-channel scale (gamma) and shift (beta).
    """
    def __init__(self, dim: int, reduction: int = 4):
        super().__init__()
        # Compression block to reduce parameters
        self.net = nn.Sequential(
            nn.Linear(dim, dim // reduction),
            nn.ReLU(),
            nn.Linear(dim // reduction, 2 * dim) # Output Gamma + Beta
        )
        
        # [CRITICAL] Identity Initialization (零初始化策略)
        # 1. Initialize weights to zero -> Output is zero initially.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        
        # 2. Bias trick: Set Gamma part to 1.0 (Identity Scale)
        # Result: At step 0, Gamma=1, Beta=0. Output = Input.
        # This guarantees performance will NOT drop below baseline.
        self.net[-1].bias.data[:dim] = 1.0

    def forward(self, text_feat: torch.Tensor):
        # text_feat: (B, N_cls, C) or (N_cls, C)
        
        # 1. Global Context Aggregation
        # We assume the text context applies to the whole image view
        if text_feat.dim() == 3:
            # (B, N, C) -> (B, C) using Max Pooling (Salient Feature Extraction)
            context = text_feat.max(dim=1)[0]
        else:
            # (N, C) -> (1, C)
            context = text_feat.max(dim=0, keepdim=True)[0]

        # 2. Generate Parameters
        params = self.net(context) # (B, 2C)
        gamma, beta = params.chunk(2, dim=-1) # (B, C), (B, C)
        
        # 3. Reshape for broadcasting over H, W
        # Output: (B, C, 1, 1)
        return gamma.view(-1, params.shape[1]//2, 1, 1), beta.view(-1, params.shape[1]//2, 1, 1)


# Text-Guided PE Rotator
class TextGuidedPERotator(nn.Module):
    def __init__(
        self,
        Cin: int,
        H: int = 24,
        W: int = 24,
        external_pe: Optional[torch.Tensor] = None,
        rotate_pe: bool = True,
        enable_text: bool = True,
        blur_mix: float = 0.3,
        jitter: bool = True,
    ):
        super().__init__()
        self.C = int(Cin)
        self.rotate_pe = rotate_pe
        self.enable_text = enable_text
        self.blur_mix = blur_mix
        self.jitter = jitter

        # Position embedding proxy
        if external_pe is None:
            raise ValueError("external_pe is required.")
        with torch.no_grad():
            pe0 = self._pe_to_proxy(external_pe, H=H, W=W)
        self.register_buffer("pe_proxy_init", pe0)

        # Blur kernel
        kernel = torch.tensor([[1., 2., 1.],[2., 4., 2.],[1., 2., 1.]], dtype=torch.float32) / 16.0
        kernel = kernel.view(1, 1, 3, 3).repeat(self.C, 1, 1, 1)
        self.register_buffer("blur_kernel", kernel)

        # FiLM modulator
        if self.enable_text:
            self.film = FiLMGenerator(self.C)
        else:
            self.film = None

    # [Helper] PE Formatting
    @staticmethod
    def _pe_to_proxy(external_pe, H, W):
        pe = external_pe

        # ---- JIT/FVCore tracing compatibility ----
        if torch.jit.is_tracing():
            # We cannot safely use round() on tracing proxy shapes.
            # Instead, infer a square grid from token length using integer sqrt,
            # then truncate to grid*grid and finally interpolate to (H,W).
            if pe.ndim == 2:
                # (L, C) where L = 1 + tokens
                L = int(pe.shape[0])  # should be constant for CLIP PE
                C = int(pe.shape[1])
                tok = pe[1:]  # (L-1, C)
                n = max(L - 1, 1)
                g = int(math.isqrt(n))
                g = max(g, 1)
                tok = tok[: g * g]  # truncate
                pe = tok.permute(1, 0).contiguous().view(1, C, g, g)
            elif pe.ndim == 3:
                # (B, L, C) -> use first in batch
                L = int(pe.shape[1])
                C = int(pe.shape[2])
                tok = pe[:1, 1:, :]  # (1, L-1, C)
                n = max(L - 1, 1)
                g = int(math.isqrt(n))
                g = max(g, 1)
                tok = tok[:, : g * g, :]  # (1, g*g, C)
                pe = tok.permute(0, 2, 1).contiguous().view(1, C, g, g)
            elif pe.ndim == 4:
                pe = pe[:1]

            if pe.shape[2] != H or pe.shape[3] != W:
                pe = F.interpolate(pe, size=(H, W), mode="bilinear", align_corners=False)
            return pe
        # ----------------------------------------

        # Original (non-tracing) logic
        if pe.ndim == 2:
            grid = int(round((pe.shape[0] - 1) ** 0.5))
            pe = pe[1:].permute(1, 0).contiguous().view(1, -1, grid, grid)
        elif pe.ndim == 3:
            grid = int(round((pe.shape[1] - 1) ** 0.5))
            pe = pe[:1, 1:].permute(0, 2, 1).contiguous().view(1, -1, grid, grid)
        elif pe.ndim == 4:
            pe = pe[:1]
        if pe.shape[2] != H or pe.shape[3] != W:
            pe = F.interpolate(pe, size=(H, W), mode="bilinear", align_corners=False)
        return pe

    def _get_latest_pe(self, H, W, external_pe):
        return self._pe_to_proxy(external_pe, H, W).to(self.pe_proxy_init.device)

    # [Core] Rotate + Modulate
    def rotate_k(self, x_spatial, k, external_pe, text_feat=None):
        pe = self._get_latest_pe(x_spatial.shape[2], x_spatial.shape[3], external_pe)
        pe_use = torch.rot90(pe, k=k, dims=(2, 3)) if (self.rotate_pe and k != 0) else pe

        if k == 0: return x_spatial

        # A. Decouple PE: subtract the original (unrotated) PE
        content = x_spatial - pe
        
        # B. Geometric rotation
        content_rot = torch.rot90(content, k=k, dims=(2, 3))

        # C. Semantic Modulation (FiLM)
        if self.enable_text and self.film is not None and text_feat is not None:
            gamma, beta = self.film(text_feat)
            
            # Ensure Batch Size Matching
            if gamma.shape[0] != content_rot.shape[0]:
                gamma = gamma.expand(content_rot.shape[0], -1, -1, -1)
                beta = beta.expand(content_rot.shape[0], -1, -1, -1)
            
            # Apply Modulation: Scale * Feature + Shift
            content_rot = gamma * content_rot + beta

        # D. Blur simulation
        if self.blur_mix > 0:
            blur = F.conv2d(content_rot, self.blur_kernel, padding=1, groups=self.C)
            content_rot = (1.0 - self.blur_mix) * content_rot + self.blur_mix * blur

        # E. Re-couple PE
        v_sim = content_rot + pe_use

        # F. Jitter simulation
        if self.jitter:
            if k == 1: v_sim = torch.roll(v_sim, shifts=1, dims=3)
            elif k == 3: v_sim = torch.roll(v_sim, shifts=1, dims=2)

        return v_sim

    def forward(self, x_spatial, aux_text_feats_list=None, external_pe=None):
        if external_pe is None: raise ValueError("external_pe required")
        
        # Ensure 4-view processing
        if isinstance(x_spatial, (list, tuple)):
             raise ValueError("Please input raw tensor (B,C,H,W), 2-view input not supported in this version.")

        out = [self.rotate_k(x_spatial, 0, external_pe)]
        for k in (1, 2, 3):
            # Select Text Feature for current view (if available)
            t_feat = aux_text_feats_list[k] if (self.enable_text and aux_text_feats_list is not None) else None
            out.append(self.rotate_k(x_spatial, k, external_pe, text_feat=t_feat))
        return out