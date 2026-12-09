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
The four annotated tracking videos in `outputs/annotated/` are included so the
deployed dashboard can switch between original footage and processed tracking
output. Other generated output files are excluded from Git.

The four source videos and the `yolov8n.pt` model weight are included in this
repository. The Streamlit dashboard reads saved results and does not run YOLO
inference.
