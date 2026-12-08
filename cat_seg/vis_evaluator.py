import os
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
from fvcore.common.file_io import PathManager
from PIL import Image
from detectron2.evaluation import DatasetEvaluator
from detectron2.utils.visualizer import Visualizer
from detectron2.data import DatasetCatalog


def _fast_hist(pred: np.ndarray, gt: np.ndarray, n: int) -> np.ndarray:
    k = (gt >= 0) & (gt < n)
    return np.bincount(n * gt[k].astype(int) + pred[k].astype(int), minlength=n * n).reshape(n, n)


def _miou_from_hist(hist: np.ndarray) -> float:
    diag = np.diag(hist).astype(np.float64)
    denom = (hist.sum(1) + hist.sum(0) - diag).astype(np.float64)
    iou = diag / np.maximum(denom, 1.0)
    valid = denom > 0
    if valid.sum() == 0:
        return 0.0
    return float(iou[valid].mean())


def _pixacc(pred: np.ndarray, gt: np.ndarray) -> float:
    if gt.size == 0:
        return 0.0
    return float((pred == gt).mean())


class SemSegPredOnlyVisEvaluator(DatasetEvaluator):
    """
    Save only prediction visualization with quality filtering.

    GT resolution priority:
      1) input['sem_seg_file_name'] if exists
      2) mapping built from DatasetCatalog (input_file_to_gt_file) if dataset_name provided
    """

    def __init__(
        self,
        output_dir: str,
        metadata,
        *,
        dataset_name: Optional[str] = None,
        threshold: float = 0.75,
        metric: str = "pixacc",   # "pixacc" or "miou"
        ignore_label: Optional[int] = None,
    ):
        self._output_dir = output_dir
        self._metadata = metadata
        self._threshold = float(threshold)
        self._metric = str(metric).lower()
        self._ignore_label = ignore_label if ignore_label is not None else getattr(metadata, "ignore_label", 255)

        os.makedirs(self._output_dir, exist_ok=True)

        if self._metric not in ("pixacc", "miou"):
            raise ValueError(f"Unsupported metric={metric}, choose from ['pixacc','miou'].")

        if hasattr(metadata, "stuff_classes") and metadata.stuff_classes is not None:
            self._num_classes = len(metadata.stuff_classes)
        else:
            self._num_classes = int(getattr(metadata, "num_classes", 0)) or 0

        # Build GT mapping like SemSegEvaluator
        self.input_file_to_gt_file: Dict[str, str] = {}
        if dataset_name is not None:
            dicts = DatasetCatalog.get(dataset_name)
            for d in dicts:
                fn = d.get("file_name", None)
                gt = d.get("sem_seg_file_name", None)
                if fn is not None and gt is not None:
                    self.input_file_to_gt_file[fn] = gt

    def reset(self):
        pass

    @staticmethod
    def _read_rgb(file_name: str) -> np.ndarray:
        img_bgr = cv2.imread(file_name, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"Failed to read image: {file_name}")
        return img_bgr[:, :, ::-1]  # RGB

    @staticmethod
    def _to_label_map(sem_seg: Any) -> np.ndarray:
        if isinstance(sem_seg, torch.Tensor):
            sem_seg = sem_seg.detach().to("cpu")
            if sem_seg.ndim == 3:
                sem_seg = sem_seg.argmax(dim=0)
            sem_seg = sem_seg.numpy()
        sem_seg = np.asarray(sem_seg)
        if sem_seg.ndim != 2:
            raise ValueError(f"Unsupported sem_seg shape: {sem_seg.shape}")
        return sem_seg.astype(np.int32)

    @staticmethod
    def _read_gt(sem_seg_file_name: str) -> np.ndarray:
        with PathManager.open(sem_seg_file_name, "rb") as f:
            gt = Image.open(f)
            gt = np.asarray(gt, dtype=np.int32)
        return gt

    def _score(self, pred: np.ndarray, gt: np.ndarray) -> float:
        mask = gt != int(self._ignore_label)
        pred_m = pred[mask]
        gt_m = gt[mask]
        if pred_m.size == 0:
            return 0.0

        if self._metric == "pixacc":
            return _pixacc(pred_m, gt_m)

        if self._num_classes <= 0:
            raise RuntimeError("metric=miou requires metadata.stuff_classes or metadata.num_classes to be set.")
        pred_m = np.clip(pred_m, 0, self._num_classes - 1)
        gt_m = np.clip(gt_m, 0, self._num_classes - 1)
        hist = _fast_hist(pred_m, gt_m, self._num_classes)
        return _miou_from_hist(hist)

    def _get_gt_path(self, inp: Dict[str, Any]) -> Optional[str]:
        # 1) prefer field in current input dict
        p = inp.get("sem_seg_file_name", None)
        if p is not None:
            return p
        # 2) fallback to mapping
        fn = inp.get("file_name", None)
        if fn is None:
            return None
        return self.input_file_to_gt_file.get(fn, None)

    def process(self, inputs: List[Dict[str, Any]], outputs: List[Dict[str, Any]]):
        for inp, out in zip(inputs, outputs):
            file_name = inp.get("file_name")
            if not file_name:
                continue

            sem = out.get("sem_seg", None)
            if sem is None:
                continue

            gt_path = self._get_gt_path(inp)
            if gt_path is None:
                # 没 GT 则无法按“正确率阈值”筛选：这里选择直接跳过
                continue

            pred_label = self._to_label_map(sem)
            gt_label = self._read_gt(gt_path)

            if pred_label.shape[:2] != gt_label.shape[:2]:
                pred_label = cv2.resize(
                    pred_label,
                    (gt_label.shape[1], gt_label.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )

            score = self._score(pred_label, gt_label)
            if score < self._threshold:
                continue

            rgb = self._read_rgb(file_name)
            if pred_label.shape[:2] != rgb.shape[:2]:
                pred_label = cv2.resize(
                    pred_label,
                    (rgb.shape[1], rgb.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )

            vis = Visualizer(rgb, self._metadata)
            vis_img = vis.draw_sem_seg(pred_label.astype(np.uint16)).get_image()  # RGB

            base = os.path.basename(file_name)
            save_path = os.path.join(self._output_dir, base)
            cv2.imwrite(save_path, vis_img[:, :, ::-1])  # BGR

    def evaluate(self) -> Optional[Dict[str, Any]]:
        return {}