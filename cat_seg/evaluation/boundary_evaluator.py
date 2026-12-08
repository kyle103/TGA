"""
Boundary-aware semantic segmentation evaluator for detectron2.

Provides ``BoundarySemSegEvaluator``, a drop-in replacement for
``SemSegEvaluator`` that additionally reports per-class Boundary IoU
and mean Boundary IoU alongside the standard metrics.

Definition
----------
For each class *c*, the boundary trimap is::

    B_c = dilate(GT_c, d) != erode(GT_c, d)

and boundary IoU is computed restricted to *B_c*::

    BIoU_c = |P_c ∩ G_c ∩ B_c| / |(P_c ∩ B_c) ∪ (G_c ∩ B_c)|

This follows Cheng et al., CVPR 2021.

.. note::

   BIoU can exceed standard IoU when false positives concentrate
   **away** from object boundaries (e.g. scattered noise).  This is
   a feature, not a bug — it tells you that boundaries are not the
   main source of error.  When boundaries *are* the weak point,
   BIoU will be lower than IoU.
"""

import itertools
import json
import logging
import os
from collections import OrderedDict

import cv2
import numpy as np
import torch
from PIL import Image

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.evaluation.sem_seg_evaluation import SemSegEvaluator
from detectron2.utils.comm import all_gather, is_main_process, synchronize
from detectron2.utils.file_io import PathManager


class BoundarySemSegEvaluator(SemSegEvaluator):
    """
    Extends ``SemSegEvaluator`` with boundary IoU metrics (Cheng et al.).

    Parameters
    ----------
    dataset_name : str
    distributed : bool
    output_dir : str or None
    boundary_width : int, float, or None
        If **int** > 0: fixed boundary width in pixels.
        If **float** in (0, 1): fraction of sqrt(H*W) — the boundary
        width is computed per image as ``round(width * sqrt(H*W))``.
        Default 0.02 gives ~8 px on a 384×384 image.
        If 0 or 0.0: disable boundary metrics.
        If ``None``: read from ``cfg.MODEL.SEM_SEG_HEAD.BOUNDARY_WIDTH``.
    """

    def __init__(
        self,
        dataset_name,
        distributed=True,
        output_dir=None,
        *,
        boundary_width=None,
        num_classes=None,
        ignore_label=None,
    ):
        super().__init__(
            dataset_name,
            distributed=distributed,
            output_dir=output_dir,
            num_classes=num_classes,
            ignore_label=ignore_label,
        )

        bw = boundary_width
        if bw is None:
            bw = 0

        if isinstance(bw, float):
            self._do_boundary = bw > 0.0
            self._is_relative = True
            self._boundary_width = bw
        else:
            self._do_boundary = int(bw) > 0
            self._is_relative = False
            self._boundary_width = int(bw)

        self._kernel_cache = {}

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self):
        super().reset()
        if self._do_boundary:
            n = self._num_classes
            self._b_tp = np.zeros(n, dtype=np.int64)
            self._b_pos_pred = np.zeros(n, dtype=np.int64)
            self._b_pos_gt = np.zeros(n, dtype=np.int64)

    # ------------------------------------------------------------------
    # Process
    # ------------------------------------------------------------------

    def process(self, inputs, outputs):
        """Accumulate standard confusion matrix + boundary counters."""
        for input_dict, output in zip(inputs, outputs):
            output_tensor = output["sem_seg"].argmax(dim=0).to(self._cpu_device)
            pred = np.array(output_tensor, dtype=np.int32)

            with PathManager.open(
                self.input_file_to_gt_file[input_dict["file_name"]], "rb"
            ) as f:
                gt = np.array(Image.open(f), dtype=np.int32)

            # ---- standard confusion matrix ----
            gt_remapped = gt.copy()
            gt_remapped[gt_remapped == self._ignore_label] = self._num_classes
            self._conf_matrix += np.bincount(
                (self._num_classes + 1) * pred.reshape(-1)
                + gt_remapped.reshape(-1),
                minlength=self._conf_matrix.size,
            ).reshape(self._conf_matrix.shape)

            self._predictions.extend(
                self.encode_json_sem_seg(pred, input_dict["file_name"])
            )

            # ---- boundary statistics ----
            if self._do_boundary:
                self._accumulate_boundary(pred, gt)

    def _accumulate_boundary(self, pred, gt):
        """
        Accumulate per-class TP / pos_pred / pos_gt inside the boundary
        trimap of each class appearing in *gt*.
        """
        kernel = self._get_kernel_for_image(pred.shape)
        n = self._num_classes

        gt_classes = np.unique(gt)
        gt_classes = gt_classes[(gt_classes >= 0) & (gt_classes < n)]

        for cls_id in gt_classes:
            cls_id = int(cls_id)
            gt_binary = (gt == cls_id).astype(np.uint8)

            if np.count_nonzero(gt_binary) < 4:
                continue

            dilated = cv2.dilate(gt_binary, kernel)
            eroded = cv2.erode(gt_binary, kernel)
            boundary_mask = dilated != eroded

            if not np.any(boundary_mask):
                continue

            b_pred = pred[boundary_mask]
            b_gt = gt[boundary_mask]

            valid = b_gt != self._ignore_label
            b_pred = b_pred[valid]
            b_gt = b_gt[valid]

            if len(b_pred) == 0:
                continue

            self._b_tp[cls_id] += np.sum(
                (b_pred == cls_id) & (b_gt == cls_id)
            )
            self._b_pos_pred[cls_id] += np.sum(b_pred == cls_id)
            self._b_pos_gt[cls_id] += np.sum(b_gt == cls_id)

    # ------------------------------------------------------------------
    # Evaluate
    # ------------------------------------------------------------------

    def evaluate(self):
        """Compute standard + boundary metrics."""
        if self._distributed:
            synchronize()
            conf_matrix_list = all_gather(self._conf_matrix)
            self._predictions = all_gather(self._predictions)
            self._predictions = list(itertools.chain(*self._predictions))

            if self._do_boundary:
                b_tp_list = all_gather(self._b_tp)
                b_pos_pred_list = all_gather(self._b_pos_pred)
                b_pos_gt_list = all_gather(self._b_pos_gt)

            if not is_main_process():
                return

            self._conf_matrix = np.zeros_like(self._conf_matrix)
            for cm in conf_matrix_list:
                self._conf_matrix += cm

            if self._do_boundary:
                self._b_tp = np.zeros_like(self._b_tp)
                self._b_pos_pred = np.zeros_like(self._b_pos_pred)
                self._b_pos_gt = np.zeros_like(self._b_pos_gt)
                for arr in b_tp_list:
                    self._b_tp += arr
                for arr in b_pos_pred_list:
                    self._b_pos_pred += arr
                for arr in b_pos_gt_list:
                    self._b_pos_gt += arr

        # ---------- save predictions ----------
        if self._output_dir:
            PathManager.mkdirs(self._output_dir)
            file_path = os.path.join(
                self._output_dir, "sem_seg_predictions.json"
            )
            with PathManager.open(file_path, "w") as f:
                f.write(json.dumps(self._predictions))

        # ---------- standard metrics ----------
        res = self._compute_standard_metrics()

        # ---------- boundary metrics ----------
        if self._do_boundary:
            self._compute_boundary_metrics(res)

        # ---------- save and return ----------
        if self._output_dir:
            file_path = os.path.join(
                self._output_dir, "sem_seg_evaluation.pth"
            )
            with PathManager.open(file_path, "wb") as f:
                torch.save(res, f)

        results = OrderedDict({"sem_seg": res})
        self._logger.info(results)
        return results

    def _compute_standard_metrics(self):
        """Compute standard IoU / ACC from the confusion matrix."""
        n = self._num_classes

        acc = np.full(n, np.nan, dtype=np.float64)
        iou = np.full(n, np.nan, dtype=np.float64)
        tp = self._conf_matrix.diagonal()[:-1].astype(np.float64)
        pos_gt = np.sum(
            self._conf_matrix[:-1, :-1], axis=0
        ).astype(np.float64)
        class_weights = pos_gt / np.sum(pos_gt)
        pos_pred = np.sum(
            self._conf_matrix[:-1, :-1], axis=1
        ).astype(np.float64)

        acc_valid = pos_gt > 0
        acc[acc_valid] = tp[acc_valid] / pos_gt[acc_valid]

        union = pos_gt + pos_pred - tp
        iou_valid = union > 0
        iou[acc_valid] = tp[acc_valid] / union[acc_valid]

        macc = np.sum(acc[acc_valid]) / np.sum(acc_valid)
        miou = np.sum(iou[acc_valid]) / np.sum(iou_valid)
        fiou = np.sum(iou[acc_valid] * class_weights[acc_valid])
        pacc = np.sum(tp) / np.sum(pos_gt)

        res = {}
        res["mIoU"] = 100.0 * miou
        res["fwIoU"] = 100.0 * fiou
        for i, name in enumerate(self._class_names):
            res[f"IoU-{name}"] = 100.0 * iou[i]
        res["mACC"] = 100.0 * macc
        res["pACC"] = 100.0 * pacc
        for i, name in enumerate(self._class_names):
            res[f"ACC-{name}"] = 100.0 * acc[i]
        return res

    def _compute_boundary_metrics(self, res):
        """Compute BIoU using the Cheng et al. (boundary-union) definition."""
        n = self._num_classes

        tp = self._b_tp.astype(np.float64)
        pos_pred = self._b_pos_pred.astype(np.float64)
        pos_gt = self._b_pos_gt.astype(np.float64)

        union = pos_pred + pos_gt - tp
        valid = union > 0

        biou = np.full(n, np.nan, dtype=np.float64)
        biou[valid] = tp[valid] / union[valid]
        bmiou = np.nansum(biou) / max(np.sum(valid), 1)

        res["BmIoU"] = float(100.0 * bmiou)
        for i, name in enumerate(self._class_names):
            res[f"BIoU-{name}"] = float(100.0 * biou[i])

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_kernel_for_image(self, shape):
        """Return the structuring element for a given image shape."""
        if self._is_relative:
            H, W = shape[:2]
            pixel_width = max(
                1, round(self._boundary_width * np.sqrt(H * W))
            )
            ksize = 2 * pixel_width + 1
        else:
            ksize = 2 * self._boundary_width + 1

        kernel = self._kernel_cache.get(ksize)
        if kernel is None:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (ksize, ksize)
            )
            self._kernel_cache[ksize] = kernel
        return kernel
