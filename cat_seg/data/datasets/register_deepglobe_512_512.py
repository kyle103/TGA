import os
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import load_sem_seg

# deepglobe 类别名（与你 deepglobe.py 的 class_list 保持一致）
DEEPGLOBE_512_512_CATEGORIES = [
    {"id": 0, "name": "urban",        "color": [128, 0, 0]},
    {"id": 1, "name": "agriculture",  "color": [0, 128, 0]},
    {"id": 2, "name": "rangeland",    "color": [128, 128, 0]},
    {"id": 3, "name": "forest",       "color": [0, 64, 0]},
    {"id": 4, "name": "water",        "color": [0, 0, 128]},
    {"id": 5, "name": "barren",       "color": [128, 128, 128]},
    {"id": 6, "name": "unknown",      "color": [0, 0, 0]},
]

def _get_deepglobe_512_512_meta():
    stuff_ids = [k["id"] for k in DEEPGLOBE_512_512_CATEGORIES]
    stuff_dataset_id_to_contiguous_id = {k: i for i, k in enumerate(stuff_ids)}
    return {
        "stuff_dataset_id_to_contiguous_id": stuff_dataset_id_to_contiguous_id,
        "stuff_classes": [k["name"] for k in DEEPGLOBE_512_512_CATEGORIES],
        "stuff_colors": [k["color"] for k in DEEPGLOBE_512_512_CATEGORIES],
    }

def register_deepglobe_512_512(root: str):
    """
    只用于推理/评估：使用 <root>/deepglobe_512_512/src 和 <root>/deepglobe_512_512/gt
    """
    meta = _get_deepglobe_512_512_meta()

    image_dir = os.path.join(root, "deepglobe_512_512", "src")
    gt_dir = os.path.join(root, "deepglobe_512_512", "gt")

    name = "deepglobe_512_512"

    DatasetCatalog.register(
        name,
        lambda x=image_dir, y=gt_dir: load_sem_seg(y, x, gt_ext="png", image_ext="png")
    )
    MetadataCatalog.get(name).set(
        image_root=image_dir,
        sem_seg_root=gt_dir,
        evaluator_type="sem_seg",
        ignore_label=255,
        **meta,
    )

# 与 register_VDD.py 一样：导入即注册
root = "datasets/OVSISBenchDataset"
register_deepglobe_512_512(root)