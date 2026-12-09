# AI-Based Smart Traffic Analysis System

Intelligent Multi-Camera Vehicle Monitoring and Traffic Analytics.

This project provides a Streamlit dashboard for reviewing four traffic-camera
videos, viewing saved vehicle tracking results, and exploring cross-camera
appearance-match candidates.

## Run the dashboard

Install the dashboard dependencies, then run:

```powershell
pip install -r requirements.txt
streamlit run frontend/dashboard.py
```

The dashboard reads tracking CSVs and camera-matching results from `outputs/`.
The generated video files are excluded from Git; the selected analytics CSVs
are included so the deployed dashboard has its statistics and charts.

The four source videos and the `yolov8n.pt` model weight are included in this
repository. The Streamlit dashboard reads saved results and does not run YOLO
inference.
