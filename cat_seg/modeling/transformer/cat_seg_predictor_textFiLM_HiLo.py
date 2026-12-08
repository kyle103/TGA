# Copyright (c) Facebook, Inc. and its affiliates.
# Modified by Bowen Cheng from: https://github.com/facebookresearch/detr/blob/master/models/detr.py
# Modified by Jian Ding from: https://github.com/facebookresearch/MaskFormer/blob/main/mask_former/modeling/transformer/transformer_predictor.py
# Modified by Heeseong Shin from: https://github.com/dingjiansw101/ZegFormer/blob/main/mask_former/mask_former_model.py
import fvcore.nn.weight_init as weight_init
import torch
from typing import Callable, Dict, List, Optional, Tuple, Union
from torch import nn
from torch.nn import functional as F

from detectron2.config import configurable
from detectron2.layers import Conv2d

from .model_lrsa_HiLo import Aggregator
from cat_seg.third_party import clip
from cat_seg.third_party import imagenet_templates

import numpy as np
import open_clip

from cat_seg.third_party.adapter_textFiLM import TextGuidedPERotator

import hashlib

# -----------------------------
# Auxiliary multi-view templates (Adapter stream only)
# -----------------------------
AUX_TEMPLATES = {
  0: ["A photo of a {}."],
  1: [
    "A photo of a {} turned sideways.",
    "A photo of a {} rotated clockwise.",
    "Rotated 90 degrees. A photo of a {}."
  ],
  2: [
    "A photo of a {} upside down.",
    "A photo of a {} inverted.",
    "Rotated 180 degrees. A photo of a {}."
  ],
  3: [
    "A photo of a {} turned sideways the other way.",
    "A photo of a {} rotated counterclockwise.",
    "Rotated 270 degrees. A photo of a {}."
  ],
}



class CATSegPredictor(nn.Module):
    @configurable
    def __init__(
        self,
        *,
        train_class_json: str,
        test_class_json: str,
        clip_pretrained: str,
        prompt_ensemble_type: str,
        text_guidance_dim: int,
        text_guidance_proj_dim: int,
        appearance_guidance_dim: int,
        appearance_guidance_proj_dim: int,
        prompt_depth: int,
        prompt_length: int,
        decoder_dims: list,
        decoder_guidance_dims: list,
        decoder_guidance_proj_dims: list,
        num_heads: int,
        num_layers: tuple,
        hidden_dims: tuple,
        pooling_sizes: tuple,
        feature_resolution: tuple,
        window_sizes: tuple,
        attention_type: str,
        use_cnn_rotate: bool = False,
        hgar_alpha: float = 0.75,
    ):
        super().__init__()

        import json
        with open(train_class_json, 'r') as f_in:
            self.class_texts = json.load(f_in)
        with open(test_class_json, 'r') as f_in:
            self.test_class_texts = json.load(f_in)
        assert self.class_texts is not None
        if self.test_class_texts is None:
            self.test_class_texts = self.class_texts

        device = "cuda" if torch.cuda.is_available() else "cpu"

        self.tokenizer = None
        if clip_pretrained == "ViT-G" or clip_pretrained == "ViT-H":
            name, pretrain = ('ViT-H-14', 'laion2b_s32b_b79k') if clip_pretrained == 'ViT-H' else ('ViT-bigG-14', 'laion2b_s39b_b160k')
            clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
                name,
                pretrained=pretrain,
                device=device,
                force_image_size=336,
            )
            self.tokenizer = open_clip.get_tokenizer(name)
        else:
            clip_model, clip_preprocess = clip.load(
                clip_pretrained, device=device, jit=False, prompt_depth=prompt_depth, prompt_length=prompt_length
            )

        # -----------------------------
        # Main stream prompt templates (Aggregator stream only)
        # Must remain "single" to keep stable semantic space (per your requirement).
        # -----------------------------
        self.prompt_ensemble_type = prompt_ensemble_type
        if self.prompt_ensemble_type == "imagenet_select":
            prompt_templates = imagenet_templates.IMAGENET_TEMPLATES_SELECT
        elif self.prompt_ensemble_type == "imagenet":
            prompt_templates = imagenet_templates.IMAGENET_TEMPLATES
        elif self.prompt_ensemble_type == "single":
            prompt_templates = ['A photo of a {} in the scene', ]
        elif self.prompt_ensemble_type == "OA_prompt":
            prompt_templates = imagenet_templates.IMAGENET_TEMPLATES_OA
        else:
            raise NotImplementedError

        self.prompt_templates = prompt_templates

        # Cache (main stream)
        self.text_features = self.class_embeddings(self.class_texts, prompt_templates, clip_model).permute(1, 0, 2).float()
        self.text_features_test = self.class_embeddings(self.test_class_texts, prompt_templates, clip_model).permute(1, 0, 2).float()

        self.clip_model = clip_model.float()
        self.clip_preprocess = clip_preprocess

        # -----------------------------
        # Adapter (aux stream) controls
        # -----------------------------
        self.use_cnn_rotate = use_cnn_rotate
        self.enable_aux_text = True
        self.aux_templates = AUX_TEMPLATES
        self._aux_cache = {}
        
        self.cnn_rotate_adapter = None
        self._adapter_in_channels = None


        if self.use_cnn_rotate:
            # 1. Determine adapter in_channels (Cin)
            if hasattr(self.clip_model, "text_projection"):
                in_channels = self.clip_model.text_projection.shape[1]
            else:
                in_channels = getattr(self.clip_model.visual, "output_dim", 512)

            self._adapter_in_channels = in_channels
            
            # 2. Prepare PE for adapter initialization
            dummy_device = device
            dummy_dtype = torch.float32
            
            if not hasattr(self.clip_model, 'visual'):
                 raise ValueError("[Rotator] CLIP has no visual module.")
            vis = self.clip_model.visual

            raw_pe = None
            if hasattr(vis, 'positional_embedding'):
                raw_pe = vis.positional_embedding.detach()
            elif hasattr(vis, 'attnpool') and hasattr(vis.attnpool, 'positional_embedding'):
                raw_pe = vis.attnpool.positional_embedding.detach()
            if raw_pe is None:
                raise ValueError("[Rotator] CLIP PE not found.")
            
            raw_pe = raw_pe.to(device=dummy_device, dtype=dummy_dtype)
            
            raw_dim = int(raw_pe.shape[-1])
            proj = getattr(vis, "proj", None)
            if proj is not None:
                proj = proj.to(device=dummy_device, dtype=dummy_dtype)
                proj_in, proj_out = int(proj.shape[0]), int(proj.shape[1])
            else:
                proj_in, proj_out = None, None

            if int(in_channels) == raw_dim:
                real_pe0 = raw_pe
            elif (proj is not None) and (int(in_channels) == proj_out) and (raw_dim == proj_in):
                real_pe0 = raw_pe @ proj
            else:
                real_pe0 = raw_pe

            # 3. Build the adapter
            self.cnn_rotate_adapter = TextGuidedPERotator(
                Cin=in_channels,
                H=24, W=24,
                external_pe=real_pe0,
                enable_text=self.enable_aux_text,
                blur_mix=0.3,
                jitter=True,
            )
            self.cnn_rotate_adapter.to(device=dummy_device, dtype=dummy_dtype)

        # build Aggregator
        transformer = Aggregator(
            text_guidance_dim=text_guidance_dim,
            text_guidance_proj_dim=text_guidance_proj_dim,
            appearance_guidance_dim=appearance_guidance_dim,
            appearance_guidance_proj_dim=appearance_guidance_proj_dim,
            decoder_dims=decoder_dims,
            decoder_guidance_dims=decoder_guidance_dims,
            decoder_guidance_proj_dims=decoder_guidance_proj_dims,
            num_layers=num_layers,
            nheads=num_heads,
            hidden_dim=hidden_dims,
            pooling_size=pooling_sizes,
            feature_resolution=feature_resolution,
            window_size=window_sizes,
            alpha=hgar_alpha,
            attention_type=attention_type,
            prompt_channel=len(prompt_templates),
            disable_spatial_refine=False,
        )
        self.transformer = transformer

        try:
            for key, mod in self.transformer.conv1_dict.items():
                req = (key == ("4" if self.use_cnn_rotate else "1"))
                for p in mod.parameters():
                    p.requires_grad = req
                mod.to(device=device, dtype=torch.float32)
        except Exception:
            pass

        self.tokens = None
        self.cache = None

    @classmethod
    def from_config(cls, cfg):
        ret = {}
        ret["train_class_json"] = cfg.MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON
        ret["test_class_json"] = cfg.MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON
        ret["clip_pretrained"] = cfg.MODEL.SEM_SEG_HEAD.CLIP_PRETRAINED
        ret["prompt_ensemble_type"] = cfg.MODEL.PROMPT_ENSEMBLE_TYPE

        ret["text_guidance_dim"] = cfg.MODEL.SEM_SEG_HEAD.TEXT_GUIDANCE_DIM
        ret["text_guidance_proj_dim"] = cfg.MODEL.SEM_SEG_HEAD.TEXT_GUIDANCE_PROJ_DIM
        ret["appearance_guidance_dim"] = cfg.MODEL.SEM_SEG_HEAD.APPEARANCE_GUIDANCE_DIM
        ret["appearance_guidance_proj_dim"] = cfg.MODEL.SEM_SEG_HEAD.APPEARANCE_GUIDANCE_PROJ_DIM

        ret["decoder_dims"] = cfg.MODEL.SEM_SEG_HEAD.DECODER_DIMS
        ret["decoder_guidance_dims"] = cfg.MODEL.SEM_SEG_HEAD.DECODER_GUIDANCE_DIMS
        ret["decoder_guidance_proj_dims"] = cfg.MODEL.SEM_SEG_HEAD.DECODER_GUIDANCE_PROJ_DIMS

        ret["prompt_depth"] = cfg.MODEL.SEM_SEG_HEAD.PROMPT_DEPTH
        ret["prompt_length"] = cfg.MODEL.SEM_SEG_HEAD.PROMPT_LENGTH

        ret["num_layers"] = cfg.MODEL.SEM_SEG_HEAD.NUM_LAYERS
        ret["num_heads"] = cfg.MODEL.SEM_SEG_HEAD.NUM_HEADS
        ret["hidden_dims"] = cfg.MODEL.SEM_SEG_HEAD.HIDDEN_DIMS
        ret["pooling_sizes"] = cfg.MODEL.SEM_SEG_HEAD.POOLING_SIZES
        ret["feature_resolution"] = cfg.MODEL.SEM_SEG_HEAD.FEATURE_RESOLUTION
        ret["window_sizes"] = cfg.MODEL.SEM_SEG_HEAD.WINDOW_SIZES
        ret["attention_type"] = cfg.MODEL.SEM_SEG_HEAD.ATTENTION_TYPE
        ret["use_cnn_rotate"] = getattr(cfg.MODEL.SEM_SEG_HEAD, "USE_CNN_ROTATE", False)
        ret["hgar_alpha"] = float(getattr(cfg.MODEL.SEM_SEG_HEAD, "HGAR_ALPHA", 0.75))
        return ret

    def _get_clip_visual_proj(self, ref_tensor: torch.Tensor) -> Optional[torch.Tensor]:
        """
        Return CLIP visual.proj if exists.
        Used to align text embedding dim (e.g. 512) -> in_channels (e.g. 768) for adapter injection.
        """
        if not hasattr(self.clip_model, "visual"):
            return None
        proj = getattr(self.clip_model.visual, "proj", None)
        if proj is None:
            return None
        return proj.to(device=ref_tensor.device, dtype=ref_tensor.dtype)

    def _ensure_adapter(self, in_channels: int, ref_tensor: torch.Tensor):
        """
        Check adapter initialization and in_channels consistency.
        """
        if self.cnn_rotate_adapter is None:
             raise RuntimeError("[CATSegPredictor] Adapter expected but not initialized in __init__!")
        if self._adapter_in_channels != in_channels:
             raise RuntimeError(f"Runtime in_channels ({in_channels}) != Init in_channels ({self._adapter_in_channels}). Optimizer won't see new params!")

    def _get_latest_aligned_pe(self, in_channels: int, ref_tensor: torch.Tensor) -> torch.Tensor:
        """
        Always fetch latest PE from current CLIP model (positional_embedding may be trainable).
        Returns aligned PE to in_channels.
        """
        if not hasattr(self.clip_model, 'visual'):
            raise ValueError("[Rotator] CLIP has no visual module.")
        vis = self.clip_model.visual

        raw_pe = None
        if hasattr(vis, 'positional_embedding'):
            raw_pe = vis.positional_embedding
        elif hasattr(vis, 'attnpool') and hasattr(vis.attnpool, 'positional_embedding'):
            raw_pe = vis.attnpool.positional_embedding
        if raw_pe is None:
            raise ValueError("[Rotator] CLIP visual positional_embedding not found (no fallback allowed).")

        raw_pe = raw_pe.to(device=ref_tensor.device, dtype=ref_tensor.dtype)
        raw_dim = int(raw_pe.shape[-1])

        proj = getattr(vis, "proj", None)
        if proj is not None:
            proj = proj.to(device=ref_tensor.device, dtype=ref_tensor.dtype)
            proj_in, proj_out = int(proj.shape[0]), int(proj.shape[1])
        else:
            proj_in, proj_out = None, None

        if int(in_channels) == raw_dim:
            return raw_pe
        if (proj is not None) and (int(in_channels) == proj_out) and (raw_dim == proj_in):
            return raw_pe @ proj

        raise ValueError(
            f"[Rotator] Cannot align LATEST PE dim to in_channels={in_channels}. "
            f"raw_pe_dim={raw_dim}, proj_shape={(tuple(proj.shape) if proj is not None else None)}"
        )

    def _hash_list(self, xs: List[str]) -> str:
        """
        Stable small fingerprint for caching keys across datasets/subsets.
        """
        h = hashlib.sha1()
        for s in xs:
            h.update(s.encode("utf-8"))
            h.update(b"\0")
        return h.hexdigest()[:16]

    @torch.no_grad()
    def _encode_text_list(self, texts: list, prompt=None, ref_tensor: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Encode a list[str] -> (N, D_text) normalized.
        """
        device = ref_tensor.device if ref_tensor is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        if self.tokenizer is not None:
            tokens = self.tokenizer(texts).to(device)
        else:
            tokens = clip.tokenize(texts).to(device)
        emb = self.clip_model.encode_text(tokens, prompt)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb

    @torch.no_grad()
    def _build_aux_text_feats_for_view(self, classnames: list, templates: list, ref_tensor: torch.Tensor, prompt=None) -> torch.Tensor:
        """
        Build aux text features for a given view:
        - Generate prompts using templates (multi-template ensemble)
        - Encode with text encoder -> (N_cls, D_text=512)
        - Project to match adapter in_channels (e.g. 768) using visual.proj when needed
        Returns:
            (N_cls, C_in) where C_in = ref_tensor.shape[1]
        """
        all_prompts = []
        counts = []  # prompts per class
        for cname in classnames:
            if ', ' in cname:
                cname = cname.split(', ')[0]
            ps = [t.format(cname) for t in templates]
            all_prompts.extend(ps)
            counts.append(len(ps))

        emb = self._encode_text_list(all_prompts, prompt=prompt, ref_tensor=ref_tensor)  # (sumP, D_text)

        # aggregate per class (mean over its prompts)
        out = []
        s = 0
        for n in counts:
            e = emb[s:s + n].mean(dim=0)
            e = e / e.norm()
            out.append(e)
            s += n
        text_feat = torch.stack(out, dim=0)  # (N_cls, D_text)

        # align dim to adapter Cin
        Cin = int(ref_tensor.shape[1])
        if text_feat.shape[-1] == Cin:
            return text_feat.to(device=ref_tensor.device, dtype=ref_tensor.dtype)

        proj = self._get_clip_visual_proj(ref_tensor)
        if proj is None:
            raise ValueError(
                f"[AuxText] text_dim={text_feat.shape[-1]} != Cin={Cin}, but CLIP visual.proj not found to align dims."
            )

        # OpenAI CLIP: visual.proj is (width, embed_dim), so text( embed_dim ) @ proj.T -> width
        if proj.ndim == 2 and text_feat.shape[-1] == proj.shape[1] and Cin == proj.shape[0]:
            text_feat = text_feat.to(device=ref_tensor.device, dtype=ref_tensor.dtype) @ proj.t()
        else:
            raise ValueError(
                f"[AuxText] Cannot use visual.proj to align dims. "
                f"text_dim={text_feat.shape[-1]}, Cin={Cin}, proj_shape={tuple(proj.shape)}"
            )

        text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
        return text_feat

    def _get_aux_text_list(self, classnames: list, ref_tensor: torch.Tensor, prompt=None):
        """
        Returns aux_text_feats_list length=4:
          [None or (N,C), (N,C), (N,C), (N,C)]
        We typically do not inject view0, but keep slot for alignment.
        """
        aux_list = [None, None, None, None]
        if not self.enable_aux_text:
            return aux_list

        # include class content and template content into cache key to avoid collisions
        cls_sig = self._hash_list([str(c) for c in classnames])
        # prompt affects encoding; we don't hash prompt tensor content, but do isolate prompt/no-prompt
        prompt_flag = bool(prompt is not None)

        for k in (1, 2, 3):
            tmpl_sig = self._hash_list([str(t) for t in self.aux_templates[k]])
            cache_key = (cls_sig, tmpl_sig, k, prompt_flag)

            if (not self.training) and (cache_key in self._aux_cache):
                aux_list[k] = self._aux_cache[cache_key].to(device=ref_tensor.device, dtype=ref_tensor.dtype)
                continue

            t = self._build_aux_text_feats_for_view(
                classnames=classnames,
                templates=self.aux_templates[k],
                ref_tensor=ref_tensor,
                prompt=prompt,
            )
            aux_list[k] = t

            if not self.training:
                # store on cuda float16/float32? keep float32 for stability
                self._aux_cache[cache_key] = t.detach().float().cpu()

        return aux_list

    def forward(self, x, vis_guidance, prompt=None, gt_cls=None):
        # unpack CLIP features (list from sem_seg_head)
        feat = x[0] if isinstance(x, (list, tuple)) else x

        # (B, L, C) -> (B, C, H, W)
        if feat.dim() == 3:
            B, L, C = feat.shape
            H = int(L ** 0.5)
            if H * H == L:
                feat = feat.permute(0, 2, 1).reshape(B, C, H, H)
            else:
                H = int((L - 1) ** 0.5)
                if H * H == (L - 1):
                    feat = feat[:, 1:, :]
                    feat = feat.permute(0, 2, 1).reshape(B, C, H, H)
                else:
                    raise ValueError(f"[Predictor] Cannot reshape feature {tuple(feat.shape)} to (B,C,H,W).")

        if self.use_cnn_rotate:
            in_channels = int(feat.shape[1])
            self._ensure_adapter(in_channels, feat)

            # latest aligned PE (must be fetched every forward when training position)
            latest_pe = self._get_latest_aligned_pe(in_channels, feat)

            # aux stream text for adapter
            classnames = self.class_texts if self.training else self.test_class_texts
            classnames = [classnames[c] for c in gt_cls] if gt_cls is not None else classnames
            aux_text_list = self._get_aux_text_list(classnames, ref_tensor=feat, prompt=prompt)

            x = self.cnn_rotate_adapter(feat, aux_text_list, external_pe=latest_pe)
        else:
            x = [feat]

        assert len(x) in (1, 4), f"Unsupported number of views: {len(x)}"

        vis = [vis_guidance[k] for k in vis_guidance.keys()][::-1]

        text = self.class_texts if self.training else self.test_class_texts
        text = [text[c] for c in gt_cls] if gt_cls is not None else text
        text = self.get_text_embeds(text, self.prompt_templates, self.clip_model, prompt)
        text = text.repeat(x[0].shape[0], 1, 1, 1)

        logit = self.transformer(
            x,
            text,
            vis,
        )

        return logit

    @torch.no_grad()
    def class_embeddings(self, classnames, templates, clip_model):
        zeroshot_weights = []
        for classname in classnames:
            if ', ' in classname:
                classname_splits = classname.split(', ')
                texts = []
                for template in templates:
                    for cls_split in classname_splits:
                        texts.append(template.format(cls_split))
            else:
                texts = [template.format(classname) for template in templates]
            if self.tokenizer is not None:
                texts = self.tokenizer(texts).cuda()
            else:
                texts = clip.tokenize(texts).cuda()
            class_embeddings = clip_model.encode_text(texts)
            class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
            if len(templates) != class_embeddings.shape[0]:
                class_embeddings = class_embeddings.reshape(len(templates), -1, class_embeddings.shape[-1]).mean(dim=1)
                class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
            zeroshot_weights.append(class_embeddings)
        zeroshot_weights = torch.stack(zeroshot_weights, dim=1).cuda()
        return zeroshot_weights

    def get_text_embeds(self, classnames, templates, clip_model, prompt=None):
        if self.cache is not None and not self.training:
            return self.cache

        if self.tokens is None or prompt is not None:
            tokens = []
            for classname in classnames:
                if ', ' in classname:
                    classname_splits = classname.split(', ')
                    texts = [template.format(classname_splits[0]) for template in templates]
                else:
                    texts = [template.format(classname) for template in templates]
                if self.tokenizer is not None:
                    texts = self.tokenizer(texts).cuda()
                else:
                    texts = clip.tokenize(texts).cuda()
                tokens.append(texts)
            tokens = torch.stack(tokens, dim=0).squeeze(1)
            if prompt is None:
                self.tokens = tokens
        else:
            tokens = self.tokens

        class_embeddings = clip_model.encode_text(tokens, prompt)
        class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
        class_embeddings = class_embeddings.unsqueeze(1)

        if not self.training:
            self.cache = class_embeddings

        return class_embeddings