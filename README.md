# TGA · Open-Vocabulary Remote Sensing Segmentation

[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

Official implementation of **"Text-Guided Geometric Adaptation in Feature Space for Efficient Open-Vocabulary Remote Sensing Segmentation"** (Hangming Pan, Yi Zhang).

Efficient open-vocabulary segmentation for remote sensing imagery, built on [CAT-Seg](https://github.com/KU-CVLAB/CAT-Seg) and [OVRS](https://github.com/caoql98/OVRS).

## Highlights

- **Single-encoder multi-view synthesis.** `TGA` renders geometrically-augmented dense features *in feature space* — PE-decoupled rotation, text-conditioned FiLM modulation, and a fixed physical-degradation operator (blur + sub-pixel roll) — so the visual encoder runs exactly once.
- **Adaptive cost-volume refinement.** `HGAR` reconstructs the noisy class-conditioned cost volume with dual-branch (local-window + global-pool) attention, Dynamic Gated Injection, and a Locally-Enhanced FFN, recovering sharp boundaries and weak zero-shot activations.

## Code ↔ Paper

| Module | File |
| --- | --- |
| TGA (geometric adapter + FiLM) | `cat_seg/third_party/adapter_textFiLM.py` |
| HGAR (dual-branch refinement) | `cat_seg/modeling/transformer/model_lrsa_HiLo.py` |
| Predictor | `cat_seg/modeling/transformer/cat_seg_predictor_textFiLM_HiLo.py` |
| Head (module routing) | `cat_seg/modeling/heads/cat_seg_head.py` |
| Model entry | `cat_seg/cat_seg_model.py` |
| Training / evaluation | `train_net.py`, `run.sh`, `eval.sh` |
| Configs | `configs/vitb_384.yaml` (iSAID), `configs/vitb_384_DLRSD.yaml` (DLRSD) |

## Datasets

Class-vocabulary JSONs for six OVSS benchmarks (iSAID, DLRSD, LoveDA, Potsdam, VDD, DeepGlobe) live in `datasets/`; dataset registration in `cat_seg/data/datasets/register_*.py`. Place raw imagery under your local dataset root (see `register_*.py` for layout).

## Install

```bash
pip install -r requirements.txt
```

Requires Linux, Python ≥ 3.8, PyTorch ≥ 1.13 with matching torchvision, and [Detectron2](https://detectron2.readthedocs.io/tutorials/install.html). See [INSTALL.md](INSTALL.md).

## Train

```bash
python train_net.py --config-file configs/vitb_384.yaml --num-gpus 8 OUTPUT_DIR outputs/train_isaid
```

## Evaluate

```bash
sh eval.sh configs/vitb_384.yaml 1 outputs/train_isaid
```

## License

[Apache 2.0](LICENSE).
