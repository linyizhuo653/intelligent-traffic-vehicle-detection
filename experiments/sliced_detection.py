import cv2
from ultralytics import YOLO
from pathlib import Path

# Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
EVALUATION_DIR = BASE_DIR / "evaluation"

# Load the model
model = YOLO(str(BASE_DIR / "yolo11s.pt"))

# Load the model
model = YOLO("../yolo11s.pt")

# Load the aerial traffic image
image = cv2.imread(str(EVALUATION_DIR / "test3.jpg"))

if image is None:
    raise ValueError("Cannot load test3.jpg")

height, width = image.shape[:2]

# Create an output image
output = image.copy()

# Divide the image into 4 regions
rows = 2
cols = 2

vehicle_classes = [2, 3, 5, 7]

total_count = 0

# Process each image slice
for row in range(rows):

    for col in range(cols):

        # Calculate slice coordinates
        x_start = col * width // cols
        y_start = row * height // rows

        x_end = (col + 1) * width // cols
        y_end = (row + 1) * height // rows

        # Crop the image
        cropped_image = image[
            y_start:y_end,
            x_start:x_end
        ]

        # Detect vehicles in the slice
        results = model.predict(
            source=cropped_image,
            imgsz=1280,
            conf=0.15,
            classes=vehicle_classes,
            verbose=False
        )

        boxes = results[0].boxes

        total_count += len(boxes)

        print(
            f"Slice ({row}, {col}): "
            f"{len(boxes)} vehicles"
        )

        for box in boxes:

            # Get local bounding box
            x1, y1, x2, y2 = (
                box.xyxy[0].tolist()
            )

            # Convert local coordinates
            # to original image coordinates
            x1 = int(x1 + x_start)
            x2 = int(x2 + x_start)

            y1 = int(y1 + y_start)
            y2 = int(y2 + y_start)

            # Get class and confidence
            class_id = int(box.cls.item())
            class_name = model.names[class_id]

            confidence = float(box.conf.item())

            # Draw bounding box
            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Draw label
            label = f"{class_name} {confidence:.2f}"

            cv2.putText(
                output,
                label,
                (x1, max(12, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (0, 255, 0),
                1
            )

# Save the result
cv2.imwrite(
    str(RESULTS_DIR / "sliced_detection_yolo11s.jpg"),
    output
)

print("\nSliced Detection Report")
print("------------------------")
print(f"Total detections: {total_count}")

# Display the result
cv2.imshow("Sliced Vehicle Detection", output)

cv2.waitKey(0)
cv2.destroyAllWindows()
