"""Booking-time inference schema validation and saved-artifact prediction."""

from hotel_ml.inference.predictor import (
    ARTIFACT_PATHS,
    GMM_SEGMENT_LABELS,
    KMEANS_SEGMENT_LABELS,
    artifact_status,
    load_model,
    predict_adr,
    predict_cancellation,
    predict_segment,
)
from hotel_ml.inference.schema import build_booking_row

__all__ = [
    "ARTIFACT_PATHS",
    "GMM_SEGMENT_LABELS",
    "KMEANS_SEGMENT_LABELS",
    "artifact_status",
    "build_booking_row",
    "load_model",
    "predict_adr",
    "predict_cancellation",
    "predict_segment",
]
