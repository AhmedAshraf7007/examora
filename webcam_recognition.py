
import cv2
from pathlib import Path
from deepface import DeepFace

# Project paths
BASE_DIR = Path(__file__).resolve().parent
REGISTERED_IMAGE = BASE_DIR / "image" / "test2.jpeg"
CAPTURE_IMAGE = BASE_DIR / "image" / "webcam_capture.jpg"


def main():
    # Check if the registered student photo exists
    if not REGISTERED_IMAGE.is_file():
        print(f"Registered image not found: {REGISTERED_IMAGE}")
        return

    # Open the default webcam
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Could not open webcam.")
        print("Check camera permissions or try camera index 1.")
        return

    print("Webcam started!")
    print("Press C to capture and verify your face.")
    print("Press Q to quit.")

    try:
        while True:
            # Capture a frame from the webcam
            success, frame = camera.read()

            if not success:
                print("Could not read from webcam.")
                break

            # Mirror the preview like a phone selfie camera
            frame = cv2.flip(frame, 1)

            # Display instructions on the camera window
            cv2.putText(
                frame,
                "C: Verify face | Q: Quit",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Show the mirrored webcam preview
            cv2.imshow("Student Face Recognition", frame)

            # Read keyboard input
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord("c"):
                # Save the captured frame
                if not cv2.imwrite(str(CAPTURE_IMAGE), frame):
                    print("Could not save webcam image.")
                    continue

                print("Image captured. Verifying face...")

                try:
                    # Compare the registered photo with the webcam image
                    result = DeepFace.verify(
                        img1_path=str(REGISTERED_IMAGE),
                        img2_path=str(CAPTURE_IMAGE),
                        model_name="ArcFace",
                        detector_backend="opencv",
                        enforce_detection=True
                    )

                    if result["verified"]:
                        print("IDENTITY VERIFIED")
                    else:
                        print("IDENTITY NOT VERIFIED")

                    print("Face distance:", result["distance"])

                except Exception as error:
                    print("Verification error:", repr(error))

    finally:
        # Release the webcam and close the window
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
