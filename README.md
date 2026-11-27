
# Intelligent Traffic Vehicle Detection System

An interactive computer vision application for vehicle detection,
multi-object tracking, traffic flow counting, and traffic data analysis
using YOLO11, ByteTrack, OpenCV, and Streamlit.

## 1. Project Overview

This project aims to automate vehicle detection and traffic flow
analysis from traffic videos.

The system detects vehicles, assigns tracking IDs, visualizes
movement trajectories, counts vehicles crossing a virtual line,
and exports structured traffic data for further analysis.

## 2. Key Features

- Vehicle detection using pre-trained YOLO11 models
- Multi-object tracking using ByteTrack
- Detection of cars, motorcycles, buses, and trucks
- Vehicle trajectory visualization
- Bidirectional line-crossing counting
- Traffic data export in CSV format
- Traffic statistics and data visualization
- Interactive Streamlit web application
- Adjustable confidence threshold and counting line
- Inference parameter optimization
- Sliced inference for small-object detection
- System performance evaluation


## Application Demo

### Dashboard

![Dashboard](assets/dashboard_home.png)

### Vehicle Detection and Tracking

![Vehicle Detection](assets/vehicle_detection.png)

### Traffic Statistics

![Traffic Statistics](assets/traffic_statistics.png)

### Traffic Flow Analysis

![Traffic Flow](results/traffic_flow.png)

### Model Optimization

![Optimization](results/optimization_comparison.png)

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| YOLO11 | Vehicle object detection |
| ByteTrack | Multi-object tracking |
| OpenCV | Image and video processing |
| NumPy | Numerical and coordinate operations |
| Pandas | Data processing and analysis |
| Matplotlib | Data visualization |
| Streamlit | Interactive web application |
| PyTorch | Deep learning framework |

## 4. System Architecture

Traffic Video
      |
      v
Video Frame Extraction
      |
      v
YOLO11 Vehicle Detection
      |
      v
ByteTrack Object Tracking
      |
      v
Trajectory and Line-Crossing Analysis
      |
      v
Traffic Statistics and CSV Export
      |
      v
Streamlit Dashboard

## 5. Project Structure

```text
YOLO_Traffic_Detection/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── experiments/
│   ├── evaluate_detection.py
│   ├── evaluate_metrics.py
│   ├── evaluate_video.py
│   ├── export_traffic_data.py
│   ├── optimize_detection.py
│   ├── sliced_detection.py
│   └── traffic_statistics.py
├── results/
├── assets/
└── data/
```

Local test videos, model weights, virtual environments,
and restricted source images are excluded from the repository.

## 6. Installation

The project was developed and tested using Python 3.14.6
in a Windows virtual environment.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Compatibility with other Python versions and operating
systems has not yet been verified.

## 7. Running the Application

```bash
python -m streamlit run app.py
```

Open the application in your browser:

http://localhost:8501

1. Upload a traffic video.
2. Adjust the confidence threshold.
3. Set the counting line position.
4. Click Start Detection.
5. Observe vehicle detection, tracking, and traffic statistics.

The model weights may be downloaded automatically
when running the application for the first time.


## Experimental Reproducibility

The original traffic videos, test images, and model weights
are not included in this repository.

To reproduce the experiments:

1. Prepare a traffic video named `traffic.mp4` and place it
   in the project root directory.
2. Create an `evaluation/` folder and add five traffic images
   named `test1.jpg` to `test5.jpg`.
3. Ensure that the required dependencies are installed.
4. The pre-trained YOLO11n and YOLO11s model weights may be
   downloaded automatically when required.

Run the following commands from the project root directory:

```bash
python experiments/evaluate_detection.py
python experiments/evaluate_video.py
python experiments/optimize_detection.py
python experiments/sliced_detection.py
python experiments/export_traffic_data.py
python experiments/traffic_statistics.py
```

Evaluation outputs and statistical charts are saved in the
`results/` directory.

To evaluate detection metrics on new test images, update
`results/manual_evaluation.csv` with corresponding ground-truth
counts and TP, FP, and FN values before running:

```bash
python experiments/evaluate_metrics.py
```

The original image evaluation is based on approximate manual
estimates. Results may vary depending on the input data,
hardware, software environment, and inference settings.

## 8. Model Optimization Experiments

Three inference configurations were tested:

| Experiment | Image Size | Confidence |
|---|---:|---:|
| Baseline | 640 | 0.25 |
| Experiment A | 1280 | 0.25 |
| Experiment B | 1280 | 0.15 |

Increasing the input image size and lowering the confidence
threshold increased the number of predicted vehicles in
several test images.

However, additional detections do not necessarily indicate
higher accuracy, as false positives may also increase.

### Small-Object Detection

A challenging aerial traffic image was used to investigate
small-object detection limitations.

| Method | Predicted Detections |
|---|---:|
| Standard YOLO11n inference | 0 |
| YOLO11n sliced inference | 8 |
| YOLO11s sliced inference | 6 |

Both models struggled with low-resolution aerial imagery.

## 9. Video Performance Evaluation

The system was evaluated on a short traffic video.

| Metric | Result |
|---|---:|
| Total frames | 689 |
| Video duration | 22.99 s |
| Original frame rate | 29.97 FPS |
| Processing time | 68.63 s |
| Processing speed | 10.04 FPS |
| Real-time factor | 0.34x |
| Manual vehicle count | 8 |
| Predicted vehicle count | 7 |
| Absolute counting error | 1 |
| Relative counting error | 12.5% |

Manual counting identified seven cars and one motorcycle.
The system recorded seven cars and no motorcycles.

The benchmark measures offline video processing performance
and excludes Streamlit interface update overhead.

## 10. Limitations

- Reduced detection performance in low-resolution aerial scenes
- Missed detections of small and heavily occluded vehicles
- Potential tracking ID switches
- Limited evaluation dataset
- Processing speed below the original video frame rate
- Preliminary image evaluation based on approximate manual counts

This project uses pre-trained models without additional
model training or fine-tuning.

## 11. Future Improvements

- Collect and annotate a larger traffic dataset
- Evaluate detection performance using verified annotations
- Fine-tune YOLO on traffic-specific datasets
- Improve small-object detection with overlapping sliced inference
- Improve tracking stability and counting reliability
- Explore GPU acceleration and real-time processing

## 12. Author

Master of Data Science Student
Monash University Malaysia

Personal project focused on computer vision,
AI application development, and traffic data analytics.

## 13. License

This project's source code is licensed under the GNU
Affero General Public License v3.0 (AGPL-3.0).

This project uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics),
which is licensed under AGPL-3.0.

Third-party images, videos, and other media remain subject
to their respective licenses and copyright restrictions.

See the [LICENSE](LICENSE) file for more details.
