"""
Standalone boundary IoU computation utility.

Computes per-class Boundary IoU (BIoU) and mean Boundary IoU (BmIoU)
for semantic segmentation evaluation.  Zero detectron2 dependency —
only numpy + opencv-python are required, so this module can be
dropped into any Python project.

Reference:
  "Boundary IoU: Improving Object-Centric Instance Segmentation
   Evaluation", Cheng et al., CVPR 2021.

Definition
----------
For each class *c* we compute the boundary trimap::

    B_c = dilate(GT_c, d) != erode(GT_c, d)

and then compute IoU restricted to pixels inside *B_c*::

    BIoU_c = |P_c ∩ G_c ∩ B_c| / |(P_c ∩ B_c) ∪ (G_c ∩ B_c)|

where *P_c* is the set of pixels predicted as class *c*, and *G_c*
is the set of ground-truth pixels of class *c*.

.. note::

   **Why can BIoU > IoU?**  The boundary trimap *B_c* includes pixels
   on *both* sides of the boundary.  False positives that lie far
   from any object boundary are excluded from the BIoU denominator.
   Therefore, if a model produces scattered FPs away from boundaries
   (common for small classes on large images), BIoU can legitimately
   exceed standard IoU.  This is valuable diagnostic information: it
   tells you that **boundaries are not the main source of error**.
"""

import numpy as np
import cv2


class BoundaryIoUComputer:
    """
    Compute boundary IoU metrics for semantic segmentation.

    Parameters
    ----------
    num_classes : int
    boundary_width : int or float
        If **int** > 0: fixed boundary width in pixels.
        If **float** in (0, 1): fraction of sqrt(H*W) — width is
        computed per image as ``round(width * sqrt(H*W))``.
        Default 0.02 gives ~8 px on a 384×384 image.
        If 0: skip boundary computation.
    ignore_label : int

    Usage::

        computer = BoundaryIoUComputer(num_classes=19, boundary_width=0.02)
        for pred, gt in dataset:
            computer.update(pred, gt)
        results = computer.compute(class_names)
        # {"mIoU": 62.3, "BmIoU": 48.7, "BIoU-road": 52.1, ...}
    """

    def __init__(self, num_classes, boundary_width=0.02, ignore_label=255):
        self._num_classes = int(num_classes)
        self._boundary_width = boundary_width
        self._ignore_label = ignore_label

        if isinstance(boundary_width, float):
            self._do_boundary = boundary_width > 0.0
            self._is_relative = True
        else:
            self._do_boundary = int(boundary_width) > 0
            self._is_relative = False
            if self._do_boundary:
                self._boundary_width = int(boundary_width)

        self._kernel_cache = {}
        self._fixed_kernel = None
        if not self._is_relative and self._do_boundary:
            ksize = 2 * self._boundary_width + 1
            self._fixed_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (ksize, ksize)
            )
        self.reset()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self):
        n = self._num_classes
        self._b_tp = np.zeros(n, dtype=np.int64)
        self._b_pos_pred = np.zeros(n, dtype=np.int64)
        self._b_pos_gt = np.zeros(n, dtype=np.int64)

    def update(self, pred, gt):
        """
        Accumulate boundary statistics from one image.

        Args:
            pred: (H, W) integer array of predicted labels.
            gt:   (H, W) integer array of ground-truth labels.
        """
        if not self._do_boundary:
            return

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

    def compute(self, class_names=None):
        """
        Compute per-class BIoU and BmIoU.

        Returns dict with ``BmIoU`` and ``BIoU-{name}`` entries.
        Classes with no boundary pixels produce ``NaN``.
        """
        n = self._num_classes
        tp = self._b_tp.astype(np.float64)
        pos_pred = self._b_pos_pred.astype(np.float64)
        pos_gt = self._b_pos_gt.astype(np.float64)

        union = pos_pred + pos_gt - tp
        valid = union > 0

        biou = np.full(n, np.nan, dtype=np.float64)
        biou[valid] = tp[valid] / union[valid]
        bmiou = np.nansum(biou) / max(np.sum(valid), 1)

        results = {"BmIoU": float(100.0 * bmiou)}
        for i in range(n):
            key = f"BIoU-{class_names[i]}" if class_names else f"BIoU-{i}"
            results[key] = float(100.0 * biou[i])
        return results

    def merge_from(self, other):
        """Merge another computer's counters (for distributed eval)."""
        if other is None:
            return
        self._b_tp += other._b_tp
        self._b_pos_pred += other._b_pos_pred
        self._b_pos_gt += other._b_pos_gt

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_kernel_for_image(self, shape):
        if not self._is_relative:
            return self._fixed_kernel

        H, W = shape[:2]
        pixel_width = max(1, round(self._boundary_width * np.sqrt(H * W)))
        ksize = 2 * pixel_width + 1

        kernel = self._kernel_cache.get(ksize)
        if kernel is None:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (ksize, ksize)
            )
            self._kernel_cache[ksize] = kernel
        return kernel
