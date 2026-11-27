import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

# Load the dataset
df = pd.read_csv(RESULTS_DIR / "traffic_data.csv")

# Check missing values
print("Missing values:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate rows:")
print(df.duplicated().sum())

# Check duplicate vehicle IDs
print("\nDuplicate vehicle IDs:")
print(df["vehicle_id"].duplicated().sum())



# Filter cars
cars = df[df["vehicle_type"] == "car"]

print("\nCar records:")
print(cars)

# Filter high-confidence detections
high_confidence = df[df["confidence"] >= 0.90]

print("\nHigh-confidence records:")
print(high_confidence)



# Count vehicles by type
vehicle_summary = df["vehicle_type"].value_counts()

print("\nVehicle type counts:")
print(vehicle_summary)

# Count vehicles by direction
direction_summary = df["direction"].value_counts()

print("\nDirection counts:")
print(direction_summary)


# Group by vehicle type
average_confidence = df.groupby(
    "vehicle_type"
)["confidence"].mean()

print("\nAverage confidence by vehicle type:")
print(average_confidence)

# Group by vehicle type and direction
traffic_summary = df.groupby(
    ["vehicle_type", "direction"]
).size()

print("\nTraffic flow summary:")
print(traffic_summary)



# Include all four vehicle types
vehicle_summary = vehicle_summary.reindex(
    ["car", "motorcycle", "bus", "truck"],
    fill_value=0
)

# Create a bar chart
plt.figure(figsize=(8, 5))

plt.bar(
    vehicle_summary.index,
    vehicle_summary.values
)

plt.title("Vehicle Count by Type")
plt.xlabel("Vehicle Type")
plt.ylabel("Number of Vehicles")

plt.tight_layout()
plt.savefig(
    RESULTS_DIR / "vehicle_count.png",
    dpi=150
)
plt.show()



# Sort records by timestamp
df = df.sort_values("timestamp")

# Calculate cumulative traffic count
df["cumulative_count"] = 1
df["cumulative_count"] = df["cumulative_count"].cumsum()

print("\nCumulative traffic data:")
print(df[["timestamp", "cumulative_count"]])

# Create a traffic flow chart
plt.figure(figsize=(8, 5))

plt.step(
    [0] + df["timestamp"].tolist(),
    [0] + df["cumulative_count"].tolist(),
    where="post"
)

plt.scatter(
    df["timestamp"],
    df["cumulative_count"]
)

plt.title("Cumulative Traffic Flow")
plt.xlabel("Video Time (seconds)")
plt.ylabel("Cumulative Vehicle Count")
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(
    RESULTS_DIR / "traffic_flow.png",
    dpi=150
)
plt.show()
