
import time
import cv2
import numpy as np
import csv
from ultralytics import YOLO
from pathlib import Path

# Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

# Load the model
model = YOLO(str(BASE_DIR / "yolo11n.pt"))

# Load the model
model = YOLO("../yolo11n.pt")

vehicle_classes = [2, 3, 5, 7]

# Store vehicle IDs and previous positions
seen_ids = set()
counted_ids = set()
previous_positions = {}
track_history = {}
max_history = 30

# Initialize crossing counts
up_count = 0
down_count = 0

# Store vehicle crossing records
traffic_records = []

# Initialize frame counter
frame_number = 0

# Initialize traffic flow statistics
traffic_counts = {
    "car": {"up": 0, "down": 0},
    "motorcycle": {"up": 0, "down": 0},
    "bus": {"up": 0, "down": 0},
    "truck": {"up": 0, "down": 0}
}

# Open the video
cap = cv2.VideoCapture(str(BASE_DIR / "traffic.mp4"))

if not cap.isOpened():
    print("Error: Cannot open video.")
    exit()

# Get video frame rate
fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    print("Error: Cannot determine video FPS.")
    cap.release()
    exit()

# Record the start time
start_time = time.perf_counter()

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    # Calculate video timestamp
    timestamp = frame_number / fps
    frame_number += 1

    # Get frame dimensions
    height, width = frame.shape[:2]

    # Define the counting line
    line_y = int(height * 0.75)

    # Detect and track vehicles
    results = model.track(
        source=frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.25,
        classes=vehicle_classes,
        verbose=False
    )

    boxes = results[0].boxes

    annotated_frame = results[0].plot()

    if boxes.id is not None:

        for box in boxes:

            # Get tracking ID
            track_id = int(box.id.item())

            seen_ids.add(track_id)

            # Get vehicle class
            class_id = int(box.cls.item())
            class_name = model.names[class_id]
            confidence = float(box.conf.item())

            # Get bounding box coordinates
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            # Calculate center point
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            # Initialize track history
            if track_id not in track_history:
                track_history[track_id] = []

            # Save the current center point
            track_history[track_id].append((cx, cy))

            # Limit the history length
            if len(track_history[track_id]) > max_history:
                track_history[track_id].pop(0)

            # Convert history to a NumPy array
            points = np.array(
                track_history[track_id],
                dtype=np.int32
            ).reshape((-1, 1, 2))

            # Draw the vehicle trajectory
            if len(points) > 1:
                cv2.polylines(
                    annotated_frame,
                    [points],
                    False,
                    (0, 255, 0),
                    3
                )

            # Draw the center point
            cv2.circle(
                annotated_frame,
                (cx, cy),
                5,
                (0, 255, 255),
                -1
            )

            # Check if the vehicle has crossed the line
            if track_id in previous_positions:

                prev_y = previous_positions[track_id]

                if track_id not in counted_ids:

                    direction = None

                    # Moving down
                    if prev_y < line_y <= cy:
                        down_count += 1
                        traffic_counts[class_name]["down"] += 1
                        direction = "down"

                    # Moving up
                    elif prev_y >= line_y > cy:
                        up_count += 1
                        traffic_counts[class_name]["up"] += 1
                        direction = "up"

                    # Save the crossing record
                    if direction is not None:
                        counted_ids.add(track_id)

                        record = {
                            "vehicle_id": track_id,
                            "vehicle_type": class_name,
                            "direction": direction,
                            "frame_number": frame_number,
                            "timestamp": round(timestamp, 2),
                            "confidence": round(confidence, 4)
                        }

                        traffic_records.append(record)

            # Update the vehicle position
            previous_positions[track_id] = cy

    # Draw the counting line
    cv2.line(
        annotated_frame,
        (0, line_y),
        (width - 1, line_y),
        (0, 0, 255),
        4
    )

    # Resize for display
    scale = min(1000 / width, 650 / height, 1.0)

    display_frame = cv2.resize(
        annotated_frame,
        (int(width * scale), int(height * scale))
    )

    # Draw the information panel
    cv2.rectangle(
        display_frame,
        (5, 5),
        (275, 240),
        (0, 0, 0),
        -1
    )

    text_lines = [
        f"Current: {len(boxes)}",
        f"Unique IDs: {len(seen_ids)}",
        f"Crossed: {len(counted_ids)}",
        f"Up: {up_count}  Down: {down_count}",
        f"Car: {sum(traffic_counts['car'].values())}",
        f"Motorcycle: {sum(traffic_counts['motorcycle'].values())}",
        f"Bus: {sum(traffic_counts['bus'].values())}",
        f"Truck: {sum(traffic_counts['truck'].values())}"
    ]

    y = 30

    for text in text_lines:
        cv2.putText(
            display_frame,
            text,
            (15, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        y += 28

    # cv2.imshow("Traffic Line Crossing", display_frame)
    #
    # if cv2.waitKey(1) & 0xFF == ord("q"):
    #     break


# Record the end time
end_time = time.perf_counter()

# Calculate total processing time
elapsed_time = end_time - start_time

# Calculate processing FPS
processing_fps = frame_number / elapsed_time

# Calculate video duration
video_duration = frame_number / fps

# Calculate real-time factor
real_time_factor = video_duration / elapsed_time

cap.release()
cv2.destroyAllWindows()

# Print the final report
print("\nTraffic Flow Report")
print("----------------------")
print(f"Unique IDs: {len(seen_ids)}")
print(f"Up: {up_count}")
print(f"Down: {down_count}")
print(f"Total crossed: {len(counted_ids)}")

# Print traffic statistics by vehicle type
print("\nTraffic Flow by Vehicle Type")
print("----------------------------------------")

print(f"{'Vehicle':<15}{'Up':<8}{'Down':<8}{'Total':<8}")

for vehicle, directions in traffic_counts.items():

    up = directions["up"]
    down = directions["down"]
    total = up + down

    print(f"{vehicle:<15}{up:<8}{down:<8}{total:<8}")


# Export traffic records to CSV
fieldnames = [
    "vehicle_id",
    "vehicle_type",
    "direction",
    "frame_number",
    "timestamp",
    "confidence"
]

with open(
    RESULTS_DIR / "video_evaluation_data.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(traffic_records)

print("\nCSV export completed successfully.")
print(f"Total records: {len(traffic_records)}")
print(f"File saved as {RESULTS_DIR / 'video_evaluation_data.csv'}")

# Print system performance report
print("\nSystem Performance Report")
print("--------------------------------")

print(f"Total frames: {frame_number}")
print(f"Original FPS: {fps:.2f}")
print(f"Video duration: {video_duration:.2f} s")
print(f"Processing time: {elapsed_time:.2f} s")
print(f"Processing FPS: {processing_fps:.2f}")
print(f"Real-time factor: {real_time_factor:.2f}x")
print(f"Predicted vehicle crossings: {len(counted_ids)}")
