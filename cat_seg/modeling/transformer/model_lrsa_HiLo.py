# --------------------------------------------------------
# CAT-Seg: Cost Aggregation for Open-vocabulary Semantic Segmentation
# Licensed under The MIT License [see LICENSE for details]
# Written by Seokju Cho and Heeseong Shin
# Modified for Remote Sensing (IRB + Dynamic Gating + HiLo Window/Global Attention)
# --------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange, repeat
from timm.layers import DropPath, to_2tuple

# =========================================================================
#  Part 1: New Modules for Remote Sensing (IRB, DynamicGate, HiLo Attention)
# =========================================================================

class IRB(nn.Module):
    """
    Inverted Residual Block (Efficient Local Feature Extraction).
    Replaces the standard MLP to better capture local texture/edges in RS images.
    """
    def __init__(self, in_features, hidden_features=None, out_features=None, ksize=3,
                 act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Conv2d(in_features, hidden_features, 1, 1, 0)
        self.act = act_layer()
        self.conv = nn.Conv2d(hidden_features, hidden_features, kernel_size=ksize,
                              padding=ksize // 2, stride=1, groups=hidden_features)
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1, 1, 0)
        self.drop = nn.Dropout(drop)

    def forward(self, x, H, W):
        # x: (B, N, C)
        B, N, C = x.shape
        x = x.permute(0, 2, 1).reshape(B, C, H, W)
        x = self.fc1(x)
        x = self.act(x)
        x = x + self.conv(x)  # depthwise conv local context
        x = self.fc2(x)
        x = self.drop(x)
        return x.reshape(B, -1, H * W).permute(0, 2, 1).contiguous()


class DynamicGate(nn.Module):
    """
    Content-Adaptive Gating.
    Lightweight MLP decides how much context to inject based on image content.
    """
    def __init__(self, dim, reduction=4):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim // reduction),
            nn.ReLU(),
            nn.Linear(dim // reduction, dim),
            nn.Sigmoid()
        )
        # Start close to identity (low context injection)
        nn.init.constant_(self.mlp[-2].bias, -4.0)

    def forward(self, x):
        # x: (B, N, C)
        x_avg = x.mean(dim=1)         # (B, C)
        gate = self.mlp(x_avg)        # (B, C)
        return gate.unsqueeze(1)      # (B, 1, C)

class HiLoGuidedAttention(nn.Module):
    """
    HiLo Guided Attention (Window Hi + Pooled Global Lo), Swin-style shift/mask supported.

    Additions:
      - Lo multi-scale pooling: lo_pool_sizes=[(6,6),(3,3)] etc.
      - Hi direction-unaware relative position bias (RPB): bias depends on (|dx|,|dy|) only.
    """
    def __init__(
        self,
        dim: int,
        guidance_dim: int,
        num_heads: int = 4,
        alpha: float = 0.5,
        window_size: int = 6,
        shift_size: int = 0,
        input_resolution=(24, 24),
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        lo_pool_sizes=((6, 6),),
        lo_pool: str = "mix",      # "avg" | "mix"
        use_hi_rpb: bool = True,
    ):
        super().__init__()
        assert dim % num_heads == 0, f"dim={dim} must be divisible by num_heads={num_heads}"
        self.dim = int(dim)
        self.guidance_dim = int(guidance_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.scale = self.head_dim ** -0.5

        # head split
        nh = int(round(self.num_heads * float(alpha)))
        nh = max(0, min(self.num_heads, nh))
        self.num_hi_heads = nh
        self.num_lo_heads = self.num_heads - nh

        # resolution & window
        H, W = to_2tuple(input_resolution)
        self.input_resolution = (int(H), int(W))
        self.window_size = int(window_size)
        self.shift_size = int(shift_size)

        if min(self.input_resolution) < self.window_size:
            self.window_size = min(self.input_resolution)
            self.shift_size = 0
        assert 0 <= self.shift_size < self.window_size

        # projections
        total_dim = self.dim + self.guidance_dim if self.guidance_dim > 0 else self.dim
        self.q = nn.Linear(total_dim, self.dim, bias=qkv_bias)
        self.k = nn.Linear(total_dim, self.dim, bias=qkv_bias)
        self.v = nn.Linear(self.dim, self.dim, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(self.dim, self.dim)
        self.proj_drop = nn.Dropout(proj_drop)

        # Lo pooling (multi-scale)
        self.lo_pool = str(lo_pool)
        self.lo_pool_sizes = self._normalize_pool_sizes(lo_pool_sizes)

        # Swin mask for shifted windows (Hi only)
        attn_mask = None
        if self.shift_size > 0:
            attn_mask = self._build_attn_mask(self.input_resolution[0], self.input_resolution[1])
        self.register_buffer("attn_mask", attn_mask, persistent=False)

        # Hi direction-unaware RPB
        self.use_hi_rpb = bool(use_hi_rpb) and (self.num_hi_heads > 0)
        if self.use_hi_rpb:
            ws = self.window_size
            # table: (hHi, ws*ws) where index = |dx|*ws + |dy|
            self.relative_position_bias_table = nn.Parameter(torch.zeros(self.num_hi_heads, ws * ws))
            # precompute index: (ws^2, ws^2)
            self.register_buffer("rel_pos_index", self._build_abs_rel_pos_index(ws), persistent=False)
            nn.init.zeros_(self.relative_position_bias_table)  # start from neutral

    @staticmethod
    def _normalize_pool_sizes(lo_pool_sizes):
        # accept (h,w) or [(h,w),(h2,w2)]
        if isinstance(lo_pool_sizes, (list, tuple)) and len(lo_pool_sizes) == 2 and isinstance(lo_pool_sizes[0], int):
            return (tuple(lo_pool_sizes),)
        # tuple/list of tuples
        out = []
        for s in lo_pool_sizes:
            assert isinstance(s, (list, tuple)) and len(s) == 2, f"Invalid lo_pool_size: {s}"
            out.append((int(s[0]), int(s[1])))
        return tuple(out)

    @staticmethod
    def _build_abs_rel_pos_index(ws: int):
        # direction-unaware: use abs(dx), abs(dy)
        coords_h = torch.arange(ws)
        coords_w = torch.arange(ws)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w))  # (2, ws, ws), PyTorch 1.10 compatible
        coords_flat = coords.reshape(2, ws * ws)                 # (2, ws^2)
        rel = coords_flat[:, :, None] - coords_flat[:, None, :]  # (2, ws^2, ws^2)
        rel = rel.abs()
        idx = rel[0] * ws + rel[1]                               # (ws^2, ws^2), in [0, ws*ws-1]
        return idx.long()

    def _get_hi_rpb(self):
        # returns (hHi, ws^2, ws^2)
        ws2 = self.window_size * self.window_size
        idx = self.rel_pos_index.view(-1)  # (ws2*ws2,)
        bias = self.relative_position_bias_table[:, idx].view(self.num_hi_heads, ws2, ws2)
        return bias

    def _build_attn_mask(self, H: int, W: int):
        ws = self.window_size
        ss = self.shift_size
        img_mask = torch.zeros((1, H, W, 1))  # 1 H W 1
        cnt = 0
        for h in (slice(0, -ws), slice(-ws, -ss), slice(-ss, None)):
            for w in (slice(0, -ws), slice(-ws, -ss), slice(-ss, None)):
                img_mask[:, h, w, :] = cnt
                cnt += 1
        mask_windows = self._window_partition(img_mask, ws)  # (nW, ws, ws, 1)
        mask_windows = mask_windows.view(-1, ws * ws)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        return attn_mask

    @staticmethod
    def _window_partition(x, window_size: int):
        B, H, W, C = x.shape
        x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
        windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
        return windows

    @staticmethod
    def _window_reverse(windows, window_size: int, H: int, W: int, B: int):
        C = windows.shape[-1]
        x = windows.view(B, H // window_size, W // window_size, window_size, window_size, C)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, C)
        return x

    def forward(self, x, H, W, guidance=None):
        """
        x: (B, N, C), N=H*W
        guidance: (B, N, G) or None
        """
        B, N, C = x.shape
        expH, expW = self.input_resolution
        assert (H, W) == (expH, expW), f"Expected {(expH, expW)}, got {(H, W)}"
        assert N == H * W
        assert H % self.window_size == 0 and W % self.window_size == 0, "H/W must be divisible by window_size"

        if guidance is not None:
            q_in = torch.cat([x, guidance], dim=-1)
            k_in = torch.cat([x, guidance], dim=-1)
        else:
            q_in = k_in = x

        q = self.q(q_in).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3).contiguous()
        k = self.k(k_in).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3).contiguous()
        v = self.v(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3).contiguous()

        # ---------------- Hi (window attention) ----------------
        out_hi = None
        if self.num_hi_heads > 0:
            q_hi = q[:, :self.num_hi_heads]
            k_hi = k[:, :self.num_hi_heads]
            v_hi = v[:, :self.num_hi_heads]

            q_img = q_hi.permute(0, 2, 1, 3).reshape(B, H, W, self.num_hi_heads * self.head_dim)
            k_img = k_hi.permute(0, 2, 1, 3).reshape(B, H, W, self.num_hi_heads * self.head_dim)
            v_img = v_hi.permute(0, 2, 1, 3).reshape(B, H, W, self.num_hi_heads * self.head_dim)

            if self.shift_size > 0:
                q_img = torch.roll(q_img, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
                k_img = torch.roll(k_img, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
                v_img = torch.roll(v_img, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))

            ws = self.window_size
            q_win = self._window_partition(q_img, ws).view(-1, ws * ws, self.num_hi_heads, self.head_dim).permute(0, 2, 1, 3)
            k_win = self._window_partition(k_img, ws).view(-1, ws * ws, self.num_hi_heads, self.head_dim).permute(0, 2, 1, 3)
            v_win = self._window_partition(v_img, ws).view(-1, ws * ws, self.num_hi_heads, self.head_dim).permute(0, 2, 1, 3)

            attn = (q_win @ k_win.transpose(-2, -1)) * self.scale  # (B*nW, hHi, ws^2, ws^2)

            # add direction-unaware RPB (Hi only)
            if self.use_hi_rpb:
                rpb = self._get_hi_rpb()  # (hHi, ws^2, ws^2)
                attn = attn + rpb.unsqueeze(0)

            # add shift mask
            if self.attn_mask is not None:
                nW = self.attn_mask.shape[0]
                attn = attn.view(B, nW, self.num_hi_heads, ws * ws, ws * ws)
                attn = attn + self.attn_mask.unsqueeze(1).unsqueeze(0)
                attn = attn.view(-1, self.num_hi_heads, ws * ws, ws * ws)

            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            out_win = attn @ v_win  # (B*nW, hHi, ws^2, d)

            out_win = out_win.permute(0, 2, 1, 3).reshape(-1, ws, ws, self.num_hi_heads * self.head_dim)
            out_img = self._window_reverse(out_win, ws, H, W, B)  # (B,H,W,hHi*d)

            if self.shift_size > 0:
                out_img = torch.roll(out_img, shifts=(self.shift_size, self.shift_size), dims=(1, 2))

            out_hi = out_img.view(B, N, self.num_hi_heads, self.head_dim).permute(0, 2, 1, 3).contiguous()

        # ---------------- Lo (multi-scale pooled attention) ----------------
        out_lo = None
        if self.num_lo_heads > 0:
            q_lo = q[:, self.num_hi_heads:]  # (B, hLo, N, d)
            k_lo = k[:, self.num_hi_heads:]
            v_lo = v[:, self.num_hi_heads:]

            # pool per-head in 2D: (B*hLo, d, H, W)
            k_lo_img = k_lo.flatten(0, 1).transpose(1, 2).reshape(-1, self.head_dim, H, W)
            v_lo_img = v_lo.flatten(0, 1).transpose(1, 2).reshape(-1, self.head_dim, H, W)

            k_tok_list, v_tok_list = [], []
            for out_sz in self.lo_pool_sizes:
                k_p = F.adaptive_avg_pool2d(k_lo_img, out_sz)
                v_p = F.adaptive_avg_pool2d(v_lo_img, out_sz)
                if self.lo_pool == "mix":
                    k_p = k_p + F.adaptive_max_pool2d(k_lo_img, out_sz)
                    v_p = v_p + F.adaptive_max_pool2d(v_lo_img, out_sz)

                k_tok_list.append(k_p.flatten(2).transpose(1, 2))  # (B*hLo, S, d)
                v_tok_list.append(v_p.flatten(2).transpose(1, 2))

            k_tok = torch.cat(k_tok_list, dim=1)  # (B*hLo, S_total, d)
            v_tok = torch.cat(v_tok_list, dim=1)

            k_tok = k_tok.view(B, self.num_lo_heads, -1, self.head_dim)
            v_tok = v_tok.view(B, self.num_lo_heads, -1, self.head_dim)

            attn = (q_lo @ k_tok.transpose(-2, -1)) * self.scale  # (B,hLo,N,S_total)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            out_lo = attn @ v_tok  # (B,hLo,N,d)

        # merge hi/lo heads
        if out_hi is None:
            out = out_lo
        elif out_lo is None:
            out = out_hi
        else:
            out = torch.cat([out_hi, out_lo], dim=1)

        out = out.transpose(1, 2).reshape(B, N, C).contiguous()
        out = self.proj_drop(self.proj(out))
        return out


class LRSARefineBlock(nn.Module):
    """
    Replaces original Swin blocks.

    Pipeline:
      CPE -> (HiLoAttn * DynamicGate) -> (IRB * DynamicGate)

    Notes:
      - HiLoAttn block_1 uses shift=0
      - HiLoAttn block_2 uses shift=window_size//2 (Swin-style cross-window mixing)
    """
    def __init__(
        self,
        dim,
        guidance_dim,
        num_heads,
        input_resolution=(24, 24),
        window_size=6,
        alpha=0.5,
        lo_pool_sizes=((6, 6), (3, 3)),
        lo_pool="mix",
        shift_size=0,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        use_prenorm=False,
    ):
        super().__init__()

        self.input_resolution = to_2tuple(input_resolution)

        self.pre_norm = nn.BatchNorm2d(dim) if use_prenorm else nn.Identity()
        self.cpe = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

        self.norm1 = norm_layer(dim)
        self.attn = HiLoGuidedAttention(
            dim=dim,
            guidance_dim=guidance_dim,
            num_heads=num_heads,
            alpha=alpha,
            window_size=window_size,
            shift_size=shift_size,
            input_resolution=self.input_resolution,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
            lo_pool_sizes=lo_pool_sizes,
            lo_pool=lo_pool,
            use_hi_rpb=True,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = IRB(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=nn.GELU,
            drop=drop,
            ksize=3
        )

        # Dynamic Gates
        self.gate_attn = DynamicGate(dim)
        self.gate_mlp = DynamicGate(dim)

    def forward(self, x, H, W, guidance=None):
        B, N, C = x.shape

        # CPE
        x2d = x.permute(0, 2, 1).reshape(B, C, H, W)
        x2d = self.pre_norm(x2d)
        x2d = self.cpe(x2d) + x2d
        x = x2d.flatten(2).transpose(1, 2).contiguous()

        # HiLo Attention + Gate
        x_norm = self.norm1(x)
        attn_out = self.attn(x_norm, H, W, guidance=guidance)
        weight_attn = self.gate_attn(x)  # (B,1,C)
        x = x + self.drop_path(weight_attn * attn_out)

        # IRB + Gate
        mlp_out = self.mlp(self.norm2(x), H, W)
        weight_mlp = self.gate_mlp(x)    # (B,1,C)
        x = x + self.drop_path(weight_mlp * mlp_out)

        return x


class SwinTransformerBlockWrapper(nn.Module):
    def __init__(
        self,
        dim,
        appearance_guidance_dim,
        input_resolution,
        nheads=4,
        window_size=6,
        alpha=0.75,
        pad_len=0
    ):
        super().__init__()
        H, W = to_2tuple(input_resolution)
        self.input_resolution = (int(H), int(W))
        self.guidance_norm = nn.LayerNorm(appearance_guidance_dim) if appearance_guidance_dim > 0 else None

        lo_pool_sizes = ((6, 6), (3, 3))

        # Block 1
        self.block_1 = LRSARefineBlock(
            dim=dim,
            guidance_dim=appearance_guidance_dim,
            num_heads=nheads,
            input_resolution=self.input_resolution,
            window_size=window_size,
            alpha=alpha,
            lo_pool_sizes=lo_pool_sizes,
            lo_pool="mix",
            shift_size=0,
            mlp_ratio=4.0,
            qkv_bias=True,
            drop=0.0,
            attn_drop=0.0,
            drop_path=0.0,
            norm_layer=nn.LayerNorm,
            use_prenorm=False,
        )

        # Block 2
        self.block_2 = LRSARefineBlock(
            dim=dim,
            guidance_dim=appearance_guidance_dim,
            num_heads=nheads,
            input_resolution=self.input_resolution,
            window_size=window_size,
            alpha=alpha,
            lo_pool_sizes=lo_pool_sizes,
            lo_pool="mix",
            shift_size=window_size // 2,
            mlp_ratio=4.0,
            qkv_bias=True,
            drop=0.0,
            attn_drop=0.0,
            drop_path=0.1,
            norm_layer=nn.LayerNorm,
            use_prenorm=False,
        )

        self.pad_len = pad_len

    def forward(self, x, appearance_guidance):
        """
        x: B C T H W
        appearance_guidance: B C H W
        """
        B, C, T, H, W = x.shape
        assert (H, W) == self.input_resolution, f"Expected {self.input_resolution}, got {(H, W)}"

        x = rearrange(x, 'B C T H W -> (B T) (H W) C')

        g = None
        if appearance_guidance is not None:
            g = repeat(appearance_guidance, 'B C H W -> (B T) (H W) C', T=T)
            if self.guidance_norm is not None:
                g = self.guidance_norm(g)

        x = self.block_1(x, H, W, guidance=g)
        x = self.block_2(x, H, W, guidance=g)

        x = rearrange(x, '(B T) (H W) C -> B C T H W', B=B, T=T, H=H, W=W)
        return x


# =========================================================================
#  Part 2: Original CAT-Seg Components (Kept for compatibility)
# =========================================================================

class LinearAttention(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, queries, keys, values):
        Q = F.elu(queries) + 1.0
        K = F.elu(keys) + 1.0
        Qh = Q.transpose(1, 2)
        # [B, H, S, D]
        Kh = K.transpose(1, 2)
        # [B, H, S, D]
        Vh = values.transpose(1, 2)
        B, H, S, D = Kh.shape
        scale = D ** -0.5
        q_mean = Qh.mean(dim=2, keepdim=True)
        score = scale * torch.matmul(q_mean, Kh.transpose(-2, -1))
        eff = torch.softmax(score, dim=-1).transpose(-1, -2) # [B, H, S, 1]
        Kh = Kh * eff * S  # [B, H, S, D]
        len_scale = S ** -0.5
        kv = torch.matmul(Kh.transpose(-2, -1) * len_scale, Vh * len_scale)
        K_mean = Kh.mean(dim=2, keepdim=True)
        z_denom = torch.matmul(Qh, K_mean.transpose(-2, -1))
        z = 1.0 / (z_denom + self.eps)
        out = torch.matmul(Qh, kv) * z
        out = out.transpose(1, 2).contiguous()
        return out


class FullAttention(nn.Module):
    def __init__(self, use_dropout=False, attention_dropout=0.1):
        super().__init__()
        self.use_dropout = use_dropout
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, q_mask=None, kv_mask=None):
        QK = torch.einsum("nlhd,nshd->nlsh", queries, keys)
        if kv_mask is not None:
            QK.masked_fill_(~(q_mask[:, :, None, None] * kv_mask[:, None, :, None]), float('-inf'))
        softmax_temp = 1. / queries.size(3) ** .5
        A = torch.softmax(softmax_temp * QK, dim=2)
        if self.use_dropout:
            A = self.dropout(A)
        queried_values = torch.einsum("nlsh,nshd->nlhd", A, values)
        return queried_values.contiguous()


class AttentionLayer(nn.Module):
    def __init__(self, hidden_dim, guidance_dim, nheads=8, attention_type='linear'):
        super().__init__()
        self.nheads = nheads
        self.q = nn.Linear(hidden_dim + guidance_dim, hidden_dim)
        self.k = nn.Linear(hidden_dim + guidance_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, hidden_dim)

        if attention_type == 'linear':
            self.attention = LinearAttention()
        elif attention_type == 'full':
            self.attention = FullAttention()
        else:
            raise NotImplementedError

    def forward(self, x, guidance):
        q = self.q(torch.cat([x, guidance], dim=-1)) if guidance is not None else self.q(x)
        k = self.k(torch.cat([x, guidance], dim=-1)) if guidance is not None else self.k(x)
        v = self.v(x)

        q = rearrange(q, 'B L (H D) -> B L H D', H=self.nheads)
        k = rearrange(k, 'B S (H D) -> B S H D', H=self.nheads)
        v = rearrange(v, 'B S (H D) -> B S H D', H=self.nheads)

        out = self.attention(q, k, v)
        out = rearrange(out, 'B L H D -> B L (H D)')
        return out


class ClassTransformerLayer(nn.Module):
    def __init__(self, hidden_dim=64, guidance_dim=64, nheads=8, attention_type='linear',
                 pooling_size=(4, 4), pad_len=256) -> None:
        super().__init__()
        self.pool = nn.AvgPool2d(pooling_size) if pooling_size is not None else nn.Identity()
        self.attention = AttentionLayer(hidden_dim, guidance_dim, nheads=nheads, attention_type=attention_type)
        self.MLP = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.pad_len = pad_len
        self.padding_tokens = nn.Parameter(torch.zeros(1, 1, hidden_dim)) if pad_len > 0 else None
        self.padding_guidance = nn.Parameter(torch.zeros(1, 1, guidance_dim)) if pad_len > 0 and guidance_dim > 0 else None

    def pool_features(self, x):
        # x: B C T H W
        B = x.size(0)
        x = rearrange(x, 'B C T H W -> (B T) C H W')
        x = self.pool(x)
        x = rearrange(x, '(B T) C H W -> B C T H W', B=B)
        return x

    def forward(self, x, guidance):
        # x: B C T H W, guidance: B T C
        B, C, T, H, W = x.size()
        x_pool = self.pool_features(x)
        *_, H_pool, W_pool = x_pool.size()

        if self.padding_tokens is not None:
            orig_len = x.size(2)
            if orig_len < self.pad_len:
                padding_tokens = repeat(self.padding_tokens, '1 1 C -> B C T H W',
                                        B=B, T=self.pad_len - orig_len, H=H_pool, W=W_pool)
                x_pool = torch.cat([x_pool, padding_tokens], dim=2)

        x_pool = rearrange(x_pool, 'B C T H W -> (B H W) T C')
        if guidance is not None:
            if self.padding_guidance is not None:
                if orig_len < self.pad_len:
                    padding_guidance = repeat(self.padding_guidance, '1 1 C -> B T C',
                                              B=B, T=self.pad_len - orig_len)
                    guidance = torch.cat([guidance, padding_guidance], dim=1)
            guidance = repeat(guidance, 'B T C -> (B H W) T C', H=H_pool, W=W_pool)

        x_pool = x_pool + self.attention(self.norm1(x_pool), guidance)
        x_pool = x_pool + self.MLP(self.norm2(x_pool))

        x_pool = rearrange(x_pool, '(B H W) T C -> (B T) C H W', H=H_pool, W=W_pool)
        x_pool = F.interpolate(x_pool, size=(H, W), mode='bilinear', align_corners=True)
        x_pool = rearrange(x_pool, '(B T) C H W -> B C T H W', B=B)

        if self.padding_tokens is not None:
            if orig_len < self.pad_len:
                x_pool = x_pool[:, :, :orig_len]

        x = x + x_pool
        return x


class AggregatorLayer(nn.Module):
    def __init__(
        self,
        hidden_dim=64,
        text_guidance_dim=512,
        appearance_guidance=512,
        nheads=4,
        input_resolution=(24, 24),
        pooling_size=(6, 6),
        window_size=6,
        alpha=0.75,
        attention_type='linear',
        pad_len=256,
        disable_spatial_refine: bool = False,
    ) -> None:
        super().__init__()
        self.disable_spatial_refine = bool(disable_spatial_refine)

        self.swin_block = SwinTransformerBlockWrapper(
            hidden_dim,
            appearance_guidance,
            input_resolution,
            nheads=nheads,
            window_size=window_size,
            alpha=alpha,
            pad_len=pad_len
        )
        self.attention = ClassTransformerLayer(
            hidden_dim,
            text_guidance_dim,
            nheads=nheads,
            attention_type=attention_type,
            pooling_size=pooling_size,
            pad_len=pad_len
        )

    def forward(self, x, appearance_guidance, text_guidance):
        # x: (B, C, T, H, W)
        if not self.disable_spatial_refine:
            x = self.swin_block(x, appearance_guidance)
        x = self.attention(x, text_guidance)
        return x

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(mid_channels // 16, mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(mid_channels // 16, mid_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, guidance_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels - guidance_channels, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)
        self.cconv = nn.Conv2d(in_channels - guidance_channels, guidance_channels, kernel_size=1, stride=1, padding=0)
        self.sconv = nn.Conv2d(1, 1, kernel_size=1, stride=1, padding=0)

    def forward(self, x, guidance=None):
        x = self.up(x)
        if guidance is not None:
            T = x.size(0) // guidance.size(0)
            attention = x.view(guidance.size(0), T, x.size(1), guidance.size(2), guidance.size(3)).mean(dim=1)
            channel_attention = attention.mean(dim=[2, 3], keepdim=True)
            spatial_attention = attention.mean(dim=1, keepdim=True)

            channel_attention = self.cconv(channel_attention)
            spatial_attention = self.sconv(spatial_attention)

            guidance = channel_attention * guidance + spatial_attention * guidance + guidance
            guidance = repeat(guidance, "B C H W -> (B T) C H W", T=T)
            x = torch.cat([x, guidance], dim=1)
        return self.conv(x)


class Aggregator(nn.Module):
    def __init__(
        self,
        text_guidance_dim=512,
        text_guidance_proj_dim=128,
        appearance_guidance_dim=512,
        appearance_guidance_proj_dim=128,
        decoder_dims=(64, 32),
        decoder_guidance_dims=(256, 128),
        decoder_guidance_proj_dims=(32, 16),
        num_layers=4,
        nheads=4,
        hidden_dim=128,
        pooling_size=(6, 6),
        feature_resolution=(24, 24),
        window_size=6,
        alpha=0.75,
        attention_type='linear',
        prompt_channel=1,
        pad_len=256,
        disable_spatial_refine: bool = False,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.disable_spatial_refine = bool(disable_spatial_refine)

        self.layers = nn.ModuleList([
            AggregatorLayer(
                hidden_dim=hidden_dim,
                text_guidance_dim=text_guidance_proj_dim,
                appearance_guidance=appearance_guidance_proj_dim,
                nheads=nheads,
                input_resolution=feature_resolution,
                pooling_size=pooling_size,
                window_size=window_size,
                attention_type=attention_type,
                pad_len=pad_len,
                disable_spatial_refine=self.disable_spatial_refine,
            ) for _ in range(num_layers)
        ])

        self.conv1_dict = nn.ModuleDict({
            "1": nn.Conv2d(prompt_channel * 1, hidden_dim, kernel_size=7, stride=1, padding=3),
            "4": nn.Conv2d(prompt_channel * 4, hidden_dim, kernel_size=7, stride=1, padding=3),
        })

        self.guidance_projection = nn.Sequential(
            nn.Conv2d(appearance_guidance_dim, appearance_guidance_proj_dim, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        ) if appearance_guidance_dim > 0 else None

        self.text_guidance_projection = nn.Sequential(
            nn.Linear(text_guidance_dim, text_guidance_proj_dim),
            nn.ReLU(),
        ) if text_guidance_dim > 0 else None

        self.decoder_guidance_projection = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(d, dp, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
            ) for d, dp in zip(decoder_guidance_dims, decoder_guidance_proj_dims)
        ]) if decoder_guidance_dims[0] > 0 else None

        self.decoder1 = Up(hidden_dim, decoder_dims[0], decoder_guidance_proj_dims[0])
        self.decoder2 = Up(decoder_dims[0], decoder_dims[1], decoder_guidance_proj_dims[1])
        self.head = nn.Conv2d(decoder_dims[1], 1, kernel_size=3, stride=1, padding=1)

        self.pad_len = pad_len

    def feature_map(self, img_feats, text_feats):
        img_feats = F.normalize(img_feats, dim=1)
        img_feats = repeat(img_feats, "B C H W -> B C T H W", T=text_feats.shape[1])

        text_feats = F.normalize(text_feats, dim=-1)   # (B, T, P, C)
        text_feats = text_feats.mean(dim=-2)           # (B, T, C)
        text_feats = F.normalize(text_feats, dim=-1)
        text_feats = repeat(text_feats, "B T C -> B C T H W", H=img_feats.shape[-2], W=img_feats.shape[-1])

        return torch.cat((img_feats, text_feats), dim=1)

    def correlation(self, img_feats, text_feats):
        n_views = len(img_feats)
        assert n_views in (1, 2, 4), f"Only support 1/2/4 views, got {n_views}"

        views = [F.normalize(v, dim=1) for v in img_feats]

        if n_views == 2:
            views[1] = torch.rot90(views[1], k=3, dims=(2, 3))
        elif n_views == 4:
            views[1] = torch.rot90(views[1], k=3, dims=(2, 3))
            views[2] = torch.rot90(views[2], k=2, dims=(2, 3))
            views[3] = torch.rot90(views[3], k=1, dims=(2, 3))

        if n_views == 1:
            img_stack = views[0].unsqueeze(1)
        else:
            img_stack = torch.stack(views, dim=1)

        text_feats = F.normalize(text_feats, dim=-1)  # (B, T, P, C)

        B, N, C, H, W = img_stack.shape
        _, T, P, _ = text_feats.shape

        img_flat = img_stack.permute(0, 1, 3, 4, 2).reshape(B, N * H * W, C).contiguous()
        text_flat = text_feats.view(B, T * P, C).transpose(1, 2).contiguous()

        corr_flat = torch.matmul(img_flat, text_flat)     # (B, N*H*W, T*P)
        corr = corr_flat.view(B, N, H, W, T, P)
        corr = corr.permute(0, 1, 5, 4, 2, 3).contiguous()  # (B, N, P, T, H, W)
        corr = corr.reshape(B, N * P, T, H, W).contiguous()

        return corr, n_views

    def corr_embed(self, x, n_views: int):
        B = x.shape[0]
        corr_embed = rearrange(x, 'B P T H W -> (B T) P H W')
        conv = self.conv1_dict[str(n_views)]
        corr_embed = conv(corr_embed)
        corr_embed = rearrange(corr_embed, '(B T) C H W -> B C T H W', B=B)
        return corr_embed

    def conv_decoder(self, x, guidance):
        B = x.shape[0]
        corr_embed = rearrange(x, 'B C T H W -> (B T) C H W')
        corr_embed = self.decoder1(corr_embed, guidance[0])
        corr_embed = self.decoder2(corr_embed, guidance[1])
        corr_embed = self.head(corr_embed)
        corr_embed = rearrange(corr_embed, '(B T) () H W -> B T H W', B=B)
        return corr_embed

    def forward(self, img_feats, text_feats, appearance_guidance):
        classes = None

        corr, n_views = self.correlation(img_feats, text_feats)

        if self.pad_len > 0 and text_feats.size(1) > self.pad_len:
            avg = corr.permute(0, 2, 1, 3, 4).flatten(-3).max(dim=-1)[0]
            classes = avg.topk(self.pad_len, dim=-1, sorted=False)[1]

            th_text = F.normalize(text_feats, dim=-1)
            th_text = torch.gather(
                th_text, dim=1,
                index=classes[..., None, None].expand(-1, -1, th_text.size(-2), th_text.size(-1))
            )
            orig_classes = text_feats.size(1)
            text_feats = th_text

            corr, n_views = self.correlation(img_feats, text_feats)

        corr_embed = self.corr_embed(corr, n_views)

        projected_guidance = None
        projected_text_guidance = None
        projected_decoder_guidance = [None, None]

        if self.guidance_projection is not None:
            projected_guidance = self.guidance_projection(appearance_guidance[0])

        if self.decoder_guidance_projection is not None:
            projected_decoder_guidance = [proj(g) for proj, g in zip(self.decoder_guidance_projection, appearance_guidance[1:])]

        if self.text_guidance_projection is not None:
            text_feats = text_feats.mean(dim=-2)
            text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
            projected_text_guidance = self.text_guidance_projection(text_feats)

        for layer in self.layers:
            corr_embed = layer(corr_embed, projected_guidance, projected_text_guidance)

        logit = self.conv_decoder(corr_embed, projected_decoder_guidance)

        if classes is not None:
            out = torch.full((logit.size(0), orig_classes, logit.size(2), logit.size(3)),
                             -100., device=logit.device)
            out.scatter_(
                dim=1,
                index=classes[..., None, None].expand(-1, -1, logit.size(-2), logit.size(-1)),
                src=logit
            )
            logit = out

        return logit
