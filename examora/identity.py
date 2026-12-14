"""
identity.py
===========
ArcFace identity verification via DeepFace.

* The registered photo is embedded ONCE at start-up and must contain exactly
  one face; otherwise the model state is FAILED and the exam cannot start.
* Each comparison is one of: MATCH, MISMATCH (ArcFace compared two faces and
  the distance was above the threshold) or ERROR (no comparison happened:
  no face found, invalid image, model error). ERROR is never a mismatch.
* `decide_identity` combines several attempts (fresh frames) so that a single
  bad frame cannot produce a confirmed mismatch.

Identity matching says nothing about liveness: a photo of the student matches
too. Liveness is handled separately in liveness.py.
"""

import traceback
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

from .config import Settings


class IdentityStatus(Enum):
    MATCH = "MATCH"
    MISMATCH = "MISMATCH"
    ERROR = "ERROR"


@dataclass
class IdentityAttempt:
    number: int
    status: IdentityStatus
    reason: str                       # OK, MISMATCH, NO_FACE_IN_IMAGE, NO_USABLE_FRAME, ...
    distance: Optional[float] = None
    threshold: Optional[float] = None
    detail: str = ""

    def describe(self) -> str:
        numbers = ""
        if self.distance is not None and self.threshold is not None:
            numbers = f" distance={self.distance:.3f} threshold={self.threshold:.3f}"
        text = f"#{self.number} {self.status.value}/{self.reason}{numbers}"
        return f"{text} ({self.detail})" if self.detail else text


@dataclass
class IdentityOutcome:
    status: IdentityStatus
    reason: str
    detail: str
    attempts: List[IdentityAttempt] = field(default_factory=list)

    @property
    def best_distance(self) -> Optional[float]:
        values = [a.distance for a in self.attempts if a.distance is not None]
        return min(values) if values else None


def decide_identity(attempts: List[IdentityAttempt], total_attempts: int,
                    confirmed_required: int) -> IdentityOutcome:
    """
    Combine attempts into one result:
      * any MATCH                          -> MATCH
      * >= confirmed_required MISMATCHes   -> MISMATCH (confirmed)
      * anything else                      -> ERROR (inconclusive, NOT a mismatch)
    """
    detail = " | ".join(a.describe() for a in attempts) or "no attempts"
    if any(a.status is IdentityStatus.MATCH for a in attempts):
        return IdentityOutcome(IdentityStatus.MATCH, "OK", detail, attempts)
    mismatches = sum(1 for a in attempts if a.status is IdentityStatus.MISMATCH)
    required = min(confirmed_required, total_attempts)
    if mismatches >= required:
        return IdentityOutcome(IdentityStatus.MISMATCH, "MISMATCH_CONFIRMED", detail, attempts)
    reason = next((a.reason for a in reversed(attempts) if a.status is IdentityStatus.ERROR),
                  "UNCONFIRMED")
    if mismatches:
        detail = f"mismatch not confirmed ({mismatches}/{required}); " + detail
        reason = "MISMATCH_UNCONFIRMED"
    return IdentityOutcome(IdentityStatus.ERROR, reason, detail, attempts)


class IdentityVerifier:
    """Loads ArcFace, embeds the reference photo and compares webcam frames."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.state = "NOT_LOADED"
        self.error = ""
        self.error_kind = ""          # "REFERENCE" (photo problem) or "MODEL" (DeepFace problem)
        self._deepface = None
        self._reference_embedding: Optional[List[float]] = None

    @property
    def available(self) -> bool:
        return self.state == "READY"

    def load(self) -> bool:
        reference = self.settings.reference_image
        if not reference.is_file():
            return self._fail("REFERENCE", f"registered photo not found: {reference}")
        try:
            from deepface import DeepFace
            self._deepface = DeepFace
            DeepFace.build_model(model_name=self.settings.model_name)
        except Exception as exc:
            traceback.print_exc()
            return self._fail("MODEL", f"{type(exc).__name__}: {exc}")
        try:
            representations = DeepFace.represent(
                img_path=str(reference),
                model_name=self.settings.model_name,
                detector_backend=self.settings.identity_detector_backend,
                enforce_detection=True,
                align=True,
            )
        except ValueError as exc:  # unreadable image or no face in the registered photo
            return self._fail("REFERENCE", f"registered photo unusable: {exc}")
        except Exception as exc:
            traceback.print_exc()
            return self._fail("MODEL", f"{type(exc).__name__}: {exc}")
        if len(representations) != 1:
            return self._fail("REFERENCE", f"registered photo must contain exactly one face "
                                           f"(found {len(representations)})")
        self._reference_embedding = [float(v) for v in representations[0]["embedding"]]
        self.state = "READY"
        return True

    def _fail(self, kind: str, message: str) -> bool:
        self.state = "FAILED"
        self.error_kind = kind
        self.error = message
        return False

    def compare(self, image, number: int = 1) -> IdentityAttempt:
        """One ArcFace comparison against the registered photo."""
        if not self.available:
            return IdentityAttempt(number, IdentityStatus.ERROR, "MODEL_UNAVAILABLE",
                                   detail=self.error or self.state)
        try:
            result = self._deepface.verify(
                img1_path=self._reference_embedding,
                img2_path=image,                      # numpy BGR frame (NOT mirrored)
                model_name=self.settings.model_name,
                detector_backend=self.settings.identity_detector_backend,
                distance_metric=self.settings.distance_metric,
                enforce_detection=True,               # no face -> exception, never a fake result
                align=True,
                threshold=self.settings.identity_threshold,
                silent=True,
            )
        except ValueError as exc:  # DeepFace's FaceNotDetected/ImgNotFound subclass ValueError
            if "could not be detected" in str(exc).lower():
                return IdentityAttempt(number, IdentityStatus.ERROR, "NO_FACE_IN_IMAGE",
                                       detail="DeepFace found no face in the webcam frame")
            return IdentityAttempt(number, IdentityStatus.ERROR, "TECHNICAL_ERROR", detail=str(exc))
        except Exception as exc:
            return IdentityAttempt(number, IdentityStatus.ERROR, "TECHNICAL_ERROR",
                                   detail=f"{type(exc).__name__}: {exc}")

        distance = result.get("distance")
        threshold = result.get("threshold")
        distance = None if distance is None else float(distance)
        threshold = None if threshold is None else float(threshold)
        if bool(result.get("verified")):
            return IdentityAttempt(number, IdentityStatus.MATCH, "OK", distance, threshold)
        return IdentityAttempt(number, IdentityStatus.MISMATCH, "MISMATCH", distance, threshold)
