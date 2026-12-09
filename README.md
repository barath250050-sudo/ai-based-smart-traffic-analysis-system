# AI-Based Smart Traffic Analysis System

Intelligent Multi-Camera Vehicle Monitoring and Traffic Analytics.

This project provides a Streamlit dashboard for reviewing four traffic-camera
videos, viewing saved vehicle tracking results, and exploring cross-camera
appearance-match candidates.

## Run the dashboard

Install the project's Python dependencies (`streamlit`, `altair`, `pandas`,
`opencv-python`, and `ultralytics`), then run:

```powershell
streamlit run frontend/dashboard.py
```

The dashboard reads tracking CSVs and camera-matching results from `outputs/`.
That directory is generated data and is intentionally excluded from Git.
Statistics and annotated footage appear after the existing processing
workflow has produced those files.

The four source videos and the `yolov8n.pt` model weight are included in this
repository.
