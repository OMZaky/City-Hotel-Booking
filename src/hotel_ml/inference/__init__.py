"""Booking-time inference schema validation and saved-artifact prediction."""

from hotel_ml.inference.predictor import (
    GMM_SEGMENT_LABELS,
    KMEANS_SEGMENT_LABELS,
    artifact_status,
    get_segment_label,
    load_model,
    predict_adr,
    predict_cancellation,
    predict_segment,
)
from hotel_ml.inference.schema import build_booking_row

__all__ = [
    "GMM_SEGMENT_LABELS",
    "KMEANS_SEGMENT_LABELS",
    "artifact_status",
    "build_booking_row",
    "get_segment_label",
    "load_model",
    "predict_adr",
    "predict_cancellation",
    "predict_segment",
]
