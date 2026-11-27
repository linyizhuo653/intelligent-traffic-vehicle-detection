
from ultralytics import YOLO
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
EVALUATION_DIR = BASE_DIR / "evaluation"

# Load the pre-trained model
model = YOLO(str(BASE_DIR / "yolo11n.pt"))

# Load the pre-trained model
model = YOLO("../yolo11n.pt")

# Define vehicle classes
vehicle_classes = [2, 3, 5, 7]

# Load test images
image_paths = sorted(
    EVALUATION_DIR.glob("*.jpg")
)

if not image_paths:
    print("No test images found.")
    raise SystemExit

# Define experimental configurations
experiments = [
    {
        "name": "Baseline",
        "imgsz": 640,
        "conf": 0.25
    },
    {
        "name": "Experiment_A",
        "imgsz": 1280,
        "conf": 0.25
    },
    {
        "name": "Experiment_B",
        "imgsz": 1280,
        "conf": 0.15
    }
]

# Store all experiment results
experiment_records = []

# Run each experiment
for experiment in experiments:

    experiment_name = experiment["name"]
    image_size = experiment["imgsz"]
    confidence = experiment["conf"]

    print(f"\nExperiment: {experiment_name}")
    print(f"Image size: {image_size}")
    print(f"Confidence: {confidence}")
    print("-" * 40)

    # Warm up the model for this image size
    model.predict(
        source=str(image_paths[0]),
        imgsz=image_size,
        conf=confidence,
        classes=vehicle_classes,
        verbose=False
    )

    # Test each image
    for image_path in image_paths:

        results = model.predict(
            source=str(image_path),
            imgsz=image_size,
            conf=confidence,
            classes=vehicle_classes,
            save=True,
            project=str(BASE_DIR / "optimization_results"),
            name=f"{experiment_name}/{image_path.stem}",
            exist_ok=True,
            verbose=False
        )

        boxes = results[0].boxes

        predicted_count = len(boxes)

        inference_time = results[0].speed["inference"]

        record = {
            "experiment": experiment_name,
            "image": image_path.name,
            "imgsz": image_size,
            "conf": confidence,
            "predicted_count": predicted_count,
            "inference_ms": round(inference_time, 2)
        }

        experiment_records.append(record)

        print(
            f"{image_path.name}: "
            f"{predicted_count} vehicles, "
            f"{inference_time:.2f} ms"
        )

# Convert records to DataFrame
df = pd.DataFrame(experiment_records)

# Export detailed results
df.to_csv(
    RESULTS_DIR / "optimization_results.csv",
    index=False,
    encoding="utf-8-sig"
)

# Summarize experiment results
summary = df.groupby("experiment", sort=False).agg(
    total_predicted=("predicted_count", "sum"),
    average_inference_ms=("inference_ms", "mean")
)

print("\nExperiment Summary:")
print(summary)

summary.to_csv(
    RESULTS_DIR / "optimization_summary.csv",
    encoding="utf-8-sig"
)

# Create a prediction comparison table
comparison = df.pivot(
    index="image",
    columns="experiment",
    values="predicted_count"
)

comparison = comparison[
    ["Baseline", "Experiment_A", "Experiment_B"]
]

print("\nDetection Count Comparison:")
print(comparison)

# Chart 1: Detection count comparison
comparison.plot(
    kind="bar",
    figsize=(10, 6),
    color=["steelblue", "orange", "seagreen"]
)

plt.title("Vehicle Detection Optimization")
plt.xlabel("Test Image")
plt.ylabel("Predicted Vehicle Count")
plt.xticks(rotation=0)
plt.legend(title="Experiment")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "optimization_comparison.png",
    dpi=150
)

plt.show()

# Chart 2: Inference time comparison
plt.figure(figsize=(9, 5))

plt.bar(
    summary.index,
    summary["average_inference_ms"],
    color=["steelblue", "orange", "seagreen"]
)

plt.title("Average Inference Time Comparison")
plt.xlabel("Experiment")
plt.ylabel("Inference Time (ms)")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "optimization_speed.png",
    dpi=150
)

plt.show()

print("\nOptimization experiments completed.")
