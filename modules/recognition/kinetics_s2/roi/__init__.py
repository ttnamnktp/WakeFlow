"""ROI preprocessing research tools. Training/inference baseline stays untouched."""

from .geometry import Box, crop_letterbox, select_target_boxes, create_roi_sequences

__all__ = ["Box", "crop_letterbox", "select_target_boxes", "create_roi_sequences"]
