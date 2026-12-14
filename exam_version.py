
import cv2
import csv
import time
from pathlib import Path
from datetime import datetime
from deepface import DeepFace

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

REGISTERED_IMAGE = BASE_DIR / "image" / "test2.jpeg"
LOG_FILE = BASE_DIR / "exam_violations.csv"

MODEL_NAME = "ArcFace"

# Run identity verification every 2 minutes
VERIFICATION_INTERVAL = 120

# Retry settings
NO_FACE_GRACE_SECONDS = 5
MISMATCH_RETRIES = 2
RETRY_DELAY_SECONDS = 2

# Multiple faces must persist before logging an event
MULTIPLE_FACE_GRACE_SECONDS = 3

# ==========================================
# EVENT LOGGING
# ==========================================

def log_event(event, details=""):
    file_exists = LOG_FILE.exists()

    with open(LOG_FILE, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow(["Timestamp", "Event", "Details"])

        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            event,
            details
        ])

    print(f"[EVENT] {event}: {details}")


# ==========================================
# FACE DETECTION
# ==========================================

def count_faces(frame, detector):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    return len(faces)


# ==========================================
# IDENTITY VERIFICATION
# ==========================================

def verify_identity(frame):
    """
    Compare the registered image with a fresh webcam frame.
    Returns True, False, or None if verification could not be completed.
    """

    for attempt in range(MISMATCH_RETRIES + 1):
        # A fresh frame is captured for every verification attempt.
        # The caller supplies the latest frame to this function.
        try:
            result = DeepFace.verify(
                img1_path=str(REGISTERED_IMAGE),
                img2_path=frame,
                model_name=MODEL_NAME,
                detector_backend="opencv",
                enforce_detection=True
            )

            print(f"Face distance: {result['distance']:.4f}")

            return bool(result["verified"])

        except Exception as error:
            print(f"Verification attempt {attempt + 1} failed: {error}")

            if attempt < MISMATCH_RETRIES:
                time.sleep(RETRY_DELAY_SECONDS)

    return None


# ==========================================
# MAIN EXAM MONITORING
# ==========================================

def main():
    if not REGISTERED_IMAGE.is_file():
        print(f"Registered image not found: {REGISTERED_IMAGE}")
        return

    detector_path = (
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )

    detector = cv2.CascadeClassifier(detector_path)

    if detector.empty():
        print("Could not load the face detector.")
        return

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Could not open webcam. Check camera permissions.")
        return

    print("\n=== AI EXAM FACE IDENTIFICATION ===")
    print("Identity verification interval: 120 seconds")
    print("Press Q to stop monitoring.\n")

    status = "Initializing..."
    last_verification_time = 0.0
    no_face_since = None
    multiple_faces_since = None

    # Used to avoid repeated event entries for the same continuous event.
    no_face_logged = False
    multiple_faces_logged = False

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Could not read from webcam.")
                break

            # Detect faces on the original frame.
            face_count = count_faces(frame, detector)
            now = time.monotonic()

            # ----------------------------------
            # No face detected
            # ----------------------------------
            if face_count == 0:
                status = "Waiting for student face..."

                no_face_since = (
                    now if no_face_since is None else no_face_since
                )

                multiple_faces_since = None
                multiple_faces_logged = False

                if (
                    now - no_face_since >= NO_FACE_GRACE_SECONDS
                    and not no_face_logged
                ):
                    log_event(
                        "Face temporarily missing",
                        "No face detected for at least 5 seconds"
                    )
                    no_face_logged = True

            # ----------------------------------
            # Multiple faces detected
            # ----------------------------------
            elif face_count > 1:
                status = "Multiple faces detected"

                multiple_faces_since = (
                    now if multiple_faces_since is None
                    else multiple_faces_since
                )

                no_face_since = None
                no_face_logged = False

                if (
                    now - multiple_faces_since
                    >= MULTIPLE_FACE_GRACE_SECONDS
                    and not multiple_faces_logged
                ):
                    log_event(
                        "Multiple faces detected",
                        f"Detected {face_count} faces"
                    )
                    multiple_faces_logged = True

            # ----------------------------------
            # Exactly one face detected
            # ----------------------------------
            else:
                no_face_since = None
                no_face_logged = False

                multiple_faces_since = None
                multiple_faces_logged = False

                # Verify identity initially and then periodically.
                if (
                    now - last_verification_time
                    >= VERIFICATION_INTERVAL
                ):
                    status = "Verifying identity..."

                    # Verify using the latest frame.
                    result = verify_identity(frame)

                    # Schedule the next check after this attempt.
                    last_verification_time = time.monotonic()

                    if result is True:
                        status = "IDENTITY VERIFIED"
                        log_event(
                            "Identity verified",
                            "Registered student matched"
                        )

                    elif result is False:
                        status = "WARNING: IDENTITY MISMATCH"

                        log_event(
                            "Identity mismatch",
                            "Face did not match the registered image "
                            "after retries"
                        )

                    else:
                        status = "Identity check unavailable"

                        log_event(
                            "Identity check unavailable",
                            "Technical or face detection error"
                        )

            # ----------------------------------
            # Display mirrored preview
            # ----------------------------------
            display_frame = cv2.flip(frame, 1)

            if "WARNING" in status or "Multiple" in status:
                color = (0, 0, 255)
            elif status == "IDENTITY VERIFIED":
                color = (0, 255, 0)
            else:
                color = (0, 200, 255)

            cv2.putText(
                display_frame,
                status,
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )

            cv2.putText(
                display_frame,
                f"Faces detected: {face_count}",
                (15, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display_frame,
                "Q: Stop monitoring",
                (15, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow("AI Exam Face Identification", display_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                log_event(
                    "Monitoring stopped",
                    "Stopped by user"
                )
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print(f"\nMonitoring ended. Event log: {LOG_FILE}")


if __name__ == "__main__":
    main()
