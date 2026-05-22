# AI-powered-surveillance-and-crowd-monitoring-system
# 🎯 AI-Powered Surveillance and Crowd Monitoring System

An intelligent real-time surveillance system that uses **YOLO-based object detection** and **OpenCV** to detect people, monitor crowd density, and trigger alerts — with support for live webcam feeds, video file input, and a web dashboard.

---

## 🚀 Features

- 🎥 **Real-time Webcam Support** — Live person detection via connected camera
- 📂 **Video File Input** — Analyze pre-recorded footage
- 🧠 **YOLO Person Detection** — High-accuracy detection using YOLOv8
- 🏃 **Motion Detection** — Identifies movement in monitored zones
- 👥 **Crowd Density Alerts** — Triggers warnings when crowd count exceeds a threshold
- 🌐 **Web Dashboard** — Monitor feeds and stats via a browser-based interface (`app.py`)

---

## 🗂️ Project Structure

```
├── 1_webcam_basic.py              # Basic webcam feed setup
├── 2_motion_detection.py          # Motion detection module
├── 3_yolo_person_detection.py     # YOLO-based person detection
├── 4_smart_detection.py           # Smart detection with logic
├── 5_smart_detection_with_video.py # Smart detection on video files
├── app.py                         # Web dashboard (Flask)
├── test_video_simple.py           # Simple video testing script
└── README.md
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.x | Core language |
| OpenCV | Video capture & image processing |
| YOLOv8 (Ultralytics) | Person detection model |
| Flask | Web dashboard backend |
| NumPy | Numerical operations |

---

## ⚙️ Installation

### 1. Clone the repository
```bash
git clone https://github.com/pratapsinghaditya425-cyber/AI-powered-surveillance-and-crowd-monitoring-system.git
cd AI-powered-surveillance-and-crowd-monitoring-system
```

### 2. Install dependencies
```bash
pip install opencv-python ultralytics flask numpy
```

---

## ▶️ How to Run

### Basic Webcam Feed
```bash
python 1_webcam_basic.py
```

### Motion Detection
```bash
python 2_motion_detection.py
```

### YOLO Person Detection (Webcam)
```bash
python 3_yolo_person_detection.py
```

### Smart Detection (with alerts)
```bash
python 4_smart_detection.py
```

### Smart Detection on a Video File
```bash
python 5_smart_detection_with_video.py
```

### Launch Web Dashboard
```bash
python app.py
```
Then open your browser at: `http://localhost:5000`

---

## 📸 Demo

> *(<img width="1845" height="901" alt="image" src="https://github.com/user-attachments/assets/b7aace5f-e511-4a21-9718-9097238a4d13" />
)*(<img width="1863" height="941" alt="Screenshot 2026-05-22 154347" src="https://github.com/user-attachments/assets/8ae4286d-ccc5-4253-ad40-4c6b29ca0db2" />
)

---

## 📌 Use Cases

- Smart city surveillance
- Event crowd management
- Security monitoring in restricted zones
- Campus or workplace safety systems

---

## 🙋‍♂️ Author

**Aditya Pratap Singh**  
AI/ML Engineer Intern | Computer Vision Enthusiast  
[LinkedIn](https://www.linkedin.com/in/aditya-pratap-singh-7530aa396/) • [GitHub](https://github.com/pratapsinghaditya425-cyber)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
