import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

# Load manual evaluation data
df = pd.read_csv(RESULTS_DIR / "manual_evaluation.csv")

# Load model inference results
speed_df = pd.read_csv(RESULTS_DIR / "detection_evaluation.csv")

# Merge the two datasets
df = pd.merge(
    df,
    speed_df[["image", "inference_ms"]],
    on="image",
    how="left"
)

# Check whether the counts are consistent

print("\nChecking evaluation data:")

print(df[["image", "predicted_count", "ground_truth",
          "tp", "fp", "fn"]].to_string(index=False))

print("\nInconsistent rows:")

print(df[
    (df["tp"] + df["fp"] != df["predicted_count"]) |
    (df["tp"] + df["fn"] != df["ground_truth"])
])

assert (df["tp"] + df["fp"] == df["predicted_count"]).all()
assert (df["tp"] + df["fn"] == df["ground_truth"]).all()

# Calculate precision
df["precision"] = df["tp"] / (
    df["tp"] + df["fp"]
)

# Calculate recall
df["recall"] = df["tp"] / (
    df["tp"] + df["fn"]
)

# Calculate F1-score
df["f1_score"] = 2 * df["tp"] / (
    2 * df["tp"] + df["fp"] + df["fn"]
)

# Display evaluation results
print("Individual Image Evaluation:")
print(df.to_string(index=False))

# Calculate overall metrics
total_tp = df["tp"].sum()
total_fp = df["fp"].sum()
total_fn = df["fn"].sum()

overall_precision = total_tp / (
    total_tp + total_fp
)

overall_recall = total_tp / (
    total_tp + total_fn
)

overall_f1 = 2 * total_tp / (
    2 * total_tp + total_fp + total_fn
)

average_inference = df["inference_ms"].mean()

# Print the overall report
print("\nOverall Evaluation Report")
print("--------------------------------")

print(f"Total TP: {total_tp}")
print(f"Total FP: {total_fp}")
print(f"Total FN: {total_fn}")

print(f"Precision: {overall_precision:.2%}")
print(f"Recall: {overall_recall:.2%}")
print(f"F1-score: {overall_f1:.2%}")

print(f"Average inference: {average_inference:.2f} ms")

# Export evaluation results
df.to_csv(
    RESULTS_DIR / "evaluation_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

# Chart 1: Ground truth vs prediction
df.set_index("image")[
    ["ground_truth", "predicted_count"]
].plot(
    kind="bar",
    figsize=(10, 6),
    color=["steelblue", "orange"]
)

plt.title("Ground Truth vs Predicted Vehicles")
plt.xlabel("Test Image")
plt.ylabel("Vehicle Count")
plt.xticks(rotation=0)
plt.legend(["Ground Truth", "Predicted"])
plt.tight_layout()
plt.savefig(
    RESULTS_DIR / "evaluation_counts.png",
    dpi=150
)
plt.show()

# Chart 2: Evaluation metrics
df.set_index("image")[
    ["precision", "recall", "f1_score"]
].plot(
    kind="bar",
    figsize=(10, 6),
    color=["steelblue", "orange", "seagreen"]
)

plt.title("Detection Performance by Image")
plt.xlabel("Test Image")
plt.ylabel("Score")
plt.ylim(0, 1.1)
plt.xticks(rotation=0)
plt.legend(["Precision", "Recall", "F1-score"])
plt.tight_layout()
plt.savefig(
    RESULTS_DIR / "evaluation_performance.png",
    dpi=150
)
plt.show()

# Chart 3: Inference time
plt.figure(figsize=(10, 6))

plt.bar(
    df["image"],
    df["inference_ms"],
    color="steelblue"
)

plt.axhline(
    y=average_inference,
    color="red",
    linestyle="--",
    label=f"Average: {average_inference:.2f} ms"
)

plt.title("Model Inference Time")
plt.xlabel("Test Image")
plt.ylabel("Inference Time (ms)")
plt.legend()
plt.tight_layout()
plt.savefig(
    RESULTS_DIR / "evaluation_speed.png",
    dpi=150
)
plt.show()

print("\nEvaluation completed successfully.")
