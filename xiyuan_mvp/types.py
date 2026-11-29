from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .apap_registration import APAPModel


@dataclass(slots=True)
class RegistrationResult:
    image_a: np.ndarray
    image_b: np.ndarray
    canvas_a: np.ndarray
    canvas_b: np.ndarray
    mask_a: np.ndarray
    mask_b: np.ndarray
    overlap_mask: np.ndarray
    homography_b_to_a: np.ndarray
    canvas_transform: np.ndarray
    match_image: np.ndarray
    metrics: dict[str, Any] = field(default_factory=dict)
    # Compact landmark projector for the accepted geometry; no dense maps.
    apap_model: APAPModel | None = None


@dataclass(slots=True)
class MaskResult:
    binary_mask: np.ndarray
    soft_mask: np.ndarray
    bbox: tuple[int, int, int, int]
    method: str = "center"


@dataclass(slots=True)
class StitchResult:
    traditional_image: np.ndarray
    final_image: np.ndarray
    registration: RegistrationResult
    mask: MaskResult
    metrics: dict[str, Any] = field(default_factory=dict)
    poisson_image: np.ndarray | None = None
    repair_region: np.ndarray | None = None
    source_images: list[np.ndarray] = field(default_factory=list)
    repair_base_image: np.ndarray | None = None
    # Actual 0/255 ownership boundary, independent of the widened repair ROI.
    seam_mask: np.ndarray | None = None
    # Optional no-reference diagnostics on the exact same native canvas.
    defect_heatmap: np.ndarray | None = None      # float32, [0, 1]
    defect_overlay: np.ndarray | None = None      # uint8 BGR
    auto_repair_mask: np.ndarray | None = None    # detector ROI before user restriction
    # N-camera panoramas: original registered pixels of the two contributors
    # wherever the pair is unambiguous, plus their joint validity.
    router_source_pair: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    # True acquisition support before border synthesis (all cameras, not a preview pair).
    valid_mask: np.ndarray | None = None
    # Explicit editable support of the last clone erasure (not limited to overlap).
    clone_mask: np.ndarray | None = None

    @property
    def has_processed_output(self):
        return bool(self.metrics.get("use_ai") or self.metrics.get("outpainting") or self.metrics.get("dynamic_clone"))

    @property
    def has_auto_pro_geometry(self):
        """True even after a post-edit: manual presets cannot replay this base."""
        return "auto_pro" in self.metrics or "source_auto_pro" in self.metrics
