
from deepface import DeepFace

try:
    result = DeepFace.verify(
        img1_path="image/test1.jpeg",
        img2_path="image/test2.jpeg",
        model_name="ArcFace",
        detector_backend="opencv"
    )

    print("Same person:", result["verified"])
    print("Face distance:", result["distance"])

except Exception as e:
    print("Error:", repr(e))
