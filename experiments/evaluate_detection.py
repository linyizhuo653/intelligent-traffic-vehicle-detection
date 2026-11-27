
from ultralytics import YOLO
from pathlib import Path
import pandas as pd

# Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results"

EVALUATION_DIR = BASE_DIR / "evaluation"

# Load the pre-trained model
model = YOLO(str(BASE_DIR / "yolo11n.pt"))

# Define vehicle classes
vehicle_classes = [2, 3, 5, 7]

# Get all test images
image_paths = sorted(EVALUATION_DIR.glob("*.jpg"))

# Store evaluation results
evaluation_records = []

# Check if test images exist
if not image_paths:
    print("No test images found.")
    raise SystemExit

# Process each image
for image_path in image_paths:

    results = model.predict(
        source=str(image_path),
        conf=0.25,
        classes=vehicle_classes,
        save=True,
        project=str(BASE_DIR / "runs" / "detect" / "evaluation_results"),
        name=image_path.stem,
        verbose=False
    )

    boxes = results[0].boxes

    predicted_count = len(boxes)

    inference_time = results[0].speed["inference"]

    record = {
        "image": image_path.name,
        "predicted_count": predicted_count,
        "inference_ms": round(inference_time, 2)
    }

    evaluation_records.append(record)

    print(f"\nImage: {image_path.name}")
    print(f"Predicted vehicles: {predicted_count}")
    print(f"Inference time: {inference_time:.2f} ms")
    print(f"Saved result: {results[0].save_dir}")

# Convert results to DataFrame
df = pd.DataFrame(evaluation_records)

print("\nEvaluation Summary:")
print(df)

# Export evaluation results
df.to_csv(
    RESULTS_DIR / "detection_evaluation.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nEvaluation results saved successfully.")
