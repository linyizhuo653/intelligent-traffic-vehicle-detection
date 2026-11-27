import streamlit as st
import cv2
import numpy as np
import pandas as pd
import tempfile
import os
from pathlib import Path

# Define project paths
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

from ultralytics import YOLO

# Configure the webpage
st.set_page_config(
    page_title="Intelligent Traffic Analysis",
    page_icon="🚗",
    layout="wide"
)

# Page title
st.title("Intelligent Traffic Vehicle Detection System")
st.subheader("YOLO11 + ByteTrack + OpenCV")

st.write(
    "Detect, track, count and analyse vehicles "
    "in traffic videos using computer vision."
)

st.divider()

# Sidebar settings
st.sidebar.header("Settings")

uploaded_video = st.sidebar.file_uploader(
    "Upload a traffic video",
    type=["mp4", "avi", "mov"]
)

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=0.95,
    value=0.25,
    step=0.05
)

line_position = st.sidebar.slider(
    "Counting Line Position",
    min_value=0.10,
    max_value=0.90,
    value=0.75,
    step=0.05
)

start_button = st.sidebar.button("Start Detection")

# Display original video
if uploaded_video is not None:

    with st.expander("Original Traffic Video"):
        st.video(uploaded_video)

else:
    st.info("Please upload a traffic video to begin.")

# Start vehicle detection
if start_button:

    if uploaded_video is None:

        st.warning("Please upload a video first.")

    else:

        # Load a fresh YOLO model
        model = YOLO(str(BASE_DIR / "yolo11n.pt"))

        vehicle_classes = [2, 3, 5, 7]

        # Save the uploaded video temporarily
        suffix = os.path.splitext(uploaded_video.name)[1]

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp_file:

            temp_file.write(uploaded_video.getvalue())
            video_path = temp_file.name

        cap = cv2.VideoCapture(video_path)

        try:

            if not cap.isOpened():
                st.error("Cannot open the uploaded video.")
                st.stop()

            fps = cap.get(cv2.CAP_PROP_FPS)

            if fps <= 0:
                st.error("Cannot determine video FPS.")
                st.stop()

            total_frames = int(
                cap.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            # Initialize tracking data
            seen_ids = set()
            counted_ids = set()
            previous_positions = {}
            track_history = {}

            max_history = 30

            up_count = 0
            down_count = 0
            frame_number = 0

            traffic_records = []

            # Initialize vehicle statistics
            traffic_counts = {
                "car": 0,
                "motorcycle": 0,
                "bus": 0,
                "truck": 0
            }

            # Create dashboard
            col1, col2, col3, col4 = st.columns(4)

            current_metric = col1.empty()
            crossed_metric = col2.empty()
            up_metric = col3.empty()
            down_metric = col4.empty()

            # Video display area
            st.subheader("Vehicle Detection and Tracking")

            video_placeholder = st.empty()

            progress_bar = st.progress(0)
            status_text = st.empty()

            # Process the video
            while cap.isOpened():

                ret, frame = cap.read()

                if not ret:
                    break

                timestamp = frame_number / fps
                frame_number += 1

                height, width = frame.shape[:2]

                line_y = int(height * line_position)

                # Detect and track vehicles
                results = model.track(
                    source=frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    conf=confidence,
                    classes=vehicle_classes,
                    verbose=False
                )

                boxes = results[0].boxes

                annotated_frame = results[0].plot()

                if boxes.id is not None:

                    for box in boxes:

                        track_id = int(box.id.item())

                        class_id = int(box.cls.item())
                        class_name = model.names[class_id]

                        score = float(box.conf.item())

                        seen_ids.add(track_id)

                        # Calculate vehicle center
                        x1, y1, x2, y2 = (
                            box.xyxy[0].tolist()
                        )

                        cx = int((x1 + x2) / 2)
                        cy = int((y1 + y2) / 2)

                        # Save tracking history
                        if track_id not in track_history:
                            track_history[track_id] = []

                        track_history[track_id].append(
                            (cx, cy)
                        )

                        if len(track_history[track_id]) > max_history:
                            track_history[track_id].pop(0)

                        # Draw trajectory
                        points = np.array(
                            track_history[track_id],
                            dtype=np.int32
                        ).reshape((-1, 1, 2))

                        if len(points) > 1:

                            cv2.polylines(
                                annotated_frame,
                                [points],
                                False,
                                (0, 255, 0),
                                3
                            )

                        # Draw center point
                        cv2.circle(
                            annotated_frame,
                            (cx, cy),
                            5,
                            (0, 255, 255),
                            -1
                        )

                        # Check line crossing
                        if track_id in previous_positions:

                            prev_y = previous_positions[track_id]

                            if track_id not in counted_ids:

                                direction = None

                                if prev_y < line_y <= cy:

                                    down_count += 1
                                    direction = "down"

                                elif prev_y >= line_y > cy:

                                    up_count += 1
                                    direction = "up"

                                if direction is not None:

                                    counted_ids.add(track_id)

                                    traffic_counts[class_name] += 1

                                    record = {
                                        "vehicle_id": track_id,
                                        "vehicle_type": class_name,
                                        "direction": direction,
                                        "frame_number": frame_number,
                                        "timestamp": round(timestamp, 2),
                                        "confidence": round(score, 4)
                                    }

                                    traffic_records.append(record)

                        previous_positions[track_id] = cy

                # Draw counting line
                cv2.line(
                    annotated_frame,
                    (0, line_y),
                    (width - 1, line_y),
                    (0, 0, 255),
                    4
                )

                # Resize the displayed frame
                scale = min(
                    1000 / width,
                    650 / height,
                    1.0
                )

                display_frame = cv2.resize(
                    annotated_frame,
                    (
                        int(width * scale),
                        int(height * scale)
                    )
                )

                # Update the webpage every 3 frames
                if frame_number == 1 or frame_number % 3 == 0:

                    video_placeholder.image(
                        display_frame,
                        channels="BGR"
                    )

                    current_metric.metric(
                        "Current Vehicles",
                        len(boxes)
                    )

                    crossed_metric.metric(
                        "Total Crossed",
                        len(counted_ids)
                    )

                    up_metric.metric("Up", up_count)
                    down_metric.metric("Down", down_count)

                    if total_frames > 0:

                        progress = min(
                            frame_number / total_frames,
                            1.0
                        )

                        progress_bar.progress(progress)

                    status_text.write(
                        f"Processing frame: {frame_number}"
                    )

            if frame_number == 0:
                st.error("No video frames could be read.")
                st.stop()

            # Update final display
            video_placeholder.image(
                display_frame,
                channels="BGR"
            )

            current_metric.metric(
                "Current Vehicles",
                len(boxes)
            )

            crossed_metric.metric(
                "Total Crossed",
                len(counted_ids)
            )

            up_metric.metric("Up", up_count)
            down_metric.metric("Down", down_count)

            progress_bar.progress(100)

            status_text.success("Video processing finished!")

            # Save results in session state
            st.session_state["traffic_records"] = traffic_records
            st.session_state["traffic_counts"] = traffic_counts
            st.session_state["video_name"] = uploaded_video.name
            st.session_state["used_confidence"] = confidence
            st.session_state["used_line"] = line_position

        finally:

            # Release resources
            cap.release()

            if os.path.exists(video_path):
                os.remove(video_path)

# Display saved detection results
if "traffic_records" in st.session_state:

    st.divider()
    st.header("Traffic Analysis Results")

    st.caption(
        f"Processed video: {st.session_state['video_name']} | "
        f"Confidence: {st.session_state['used_confidence']} | "
        f"Counting line: {st.session_state['used_line']}"
    )

    columns = [
        "vehicle_id",
        "vehicle_type",
        "direction",
        "frame_number",
        "timestamp",
        "confidence"
    ]

    df = pd.DataFrame(
        st.session_state["traffic_records"],
        columns=columns
    )

    st.subheader("Vehicle Crossing Records")

    st.dataframe(df)

    st.subheader("Vehicle Count by Type")

    summary = pd.Series(
        st.session_state["traffic_counts"]
    )

    st.bar_chart(summary)

    if not df.empty:

        st.subheader("Cumulative Traffic Flow")

        df = df.sort_values("timestamp").copy()

        df["cumulative_count"] = range(
            1, len(df) + 1
        )

        st.line_chart(
            df.set_index("timestamp")["cumulative_count"]
        )

    else:

        st.info("No vehicle crossings were recorded.")

    # Download CSV
    csv_data = df[columns].to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="Download Traffic Data (CSV)",
        data=csv_data,
        file_name="results/traffic_data.csv",
        mime="text/csv"
    )



# import streamlit as st
#
# # Configure the webpage
# st.set_page_config(
#     page_title="Intelligent Traffic Analysis",
#     page_icon="🚗",
#     layout="wide"
# )
#
# # Page title
# st.title("Intelligent Traffic Vehicle Detection System")
#
# # Subtitle
# st.subheader("YOLO11 + ByteTrack + OpenCV")
#
# # Project introduction
# st.write(
#     "This application detects, tracks and counts vehicles "
#     "in traffic videos using computer vision."
# )
#
# # Divider
# st.divider()
#
# # Sidebar
# st.sidebar.header("Settings")
#
# # Upload a video
# uploaded_video = st.sidebar.file_uploader(
#     "Upload a traffic video",
#     type=["mp4", "avi", "mov"]
# )
#
# # Confidence threshold
# confidence = st.sidebar.slider(
#     "Confidence Threshold",
#     min_value=0.10,
#     max_value=0.95,
#     value=0.25,
#     step=0.05
# )
#
# # Counting line position
# line_position = st.sidebar.slider(
#     "Counting Line Position",
#     min_value=0.10,
#     max_value=0.90,
#     value=0.75,
#     step=0.05
# )
#
# # Start button
# start_button = st.sidebar.button("Start Detection")
#
# # Display the uploaded video
# if uploaded_video is not None:
#     st.subheader("Original Traffic Video")
#     st.video(uploaded_video)
# else:
#     st.info("Please upload a traffic video to begin.")
#
# # Display selected settings
# if start_button:
#     if uploaded_video is None:
#         st.warning("Please upload a video first.")
#     else:
#         st.success("Video and settings are ready!")
#         st.write("Confidence threshold:", confidence)
#         st.write("Counting line position:", line_position)
