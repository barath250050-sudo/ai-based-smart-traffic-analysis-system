import sys
from pathlib import Path

import streamlit as st
import altair as alt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.video_input import discover_videos, tracked_output_paths


VIDEOS: dict[str, dict[str, Path]] = {}
for video_path in discover_videos():
    tracked_video, tracked_csv = tracked_output_paths(video_path)
    VIDEOS[video_path.name] = {
        "video": video_path,
        "tracked_video": tracked_video,
        "tracked_csv": tracked_csv,
    }
MATCHING_FILE = "outputs/camera_matching_results.csv"
VEHICLE_TYPES = ("car", "bus", "truck")
VEHICLE_TYPE_LABELS = {
    "car": "Total Cars",
    "bus": "Total Buses",
    "truck": "Total Trucks",
}


def project_file(relative_path: str | Path) -> Path:
    return PROJECT_ROOT / relative_path


@st.cache_data(show_spinner=False)
def read_csv_file(path: str, _modified_ns: int) -> pd.DataFrame:
    return pd.read_csv(path)


def load_csv(relative_path: str | Path) -> pd.DataFrame:
    path = project_file(relative_path)
    if not path.is_file():
        return pd.DataFrame()
    try:
        return read_csv_file(str(path), path.stat().st_mtime_ns)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()


def summarize_camera(data: pd.DataFrame) -> dict[str, int]:
    if data.empty or "Vehicle ID" not in data.columns:
        return {
            "observations": 0,
            "unique_vehicles": 0,
            **{vehicle_type: 0 for vehicle_type in VEHICLE_TYPES},
        }

    valid_rows = data.dropna(subset=["Vehicle ID"])
    unique_vehicles = int(valid_rows["Vehicle ID"].nunique())
    type_counts = {vehicle_type: 0 for vehicle_type in VEHICLE_TYPES}

    if "Vehicle Type" in valid_rows.columns:
        typed_rows = valid_rows[["Vehicle ID", "Vehicle Type"]].copy()
        typed_rows["Vehicle Type"] = (
            typed_rows["Vehicle Type"].astype("string").str.strip().str.casefold()
        )
        typed_rows = typed_rows.dropna(subset=["Vehicle Type"])
        typed_rows = typed_rows[typed_rows["Vehicle Type"].ne("")]
        dominant_types = typed_rows.groupby("Vehicle ID")["Vehicle Type"].agg(
            lambda labels: labels.value_counts().index[0]
        )
        counts = dominant_types.value_counts()
        type_counts.update(
            {vehicle_type: int(counts.get(vehicle_type, 0)) for vehicle_type in VEHICLE_TYPES}
        )

    return {
        "observations": int(len(valid_rows)),
        "unique_vehicles": unique_vehicles,
        **type_counts,
    }


st.set_page_config(
    page_title="AI-Based Smart Traffic Analysis System",
    page_icon=":material/directions_car:",
    layout="wide",
)

st.title("AI-BASED SMART TRAFFIC ANALYSIS SYSTEM", icon=":material/directions_car:")
st.caption("Intelligent Multi-Camera Vehicle Monitoring and Traffic Analytics.")
st.markdown(
    "Monitor four camera feeds, review vehicle classification and traffic activity, "
    "and explore cross-camera appearance candidates from existing results."
)

camera_results = {
    video_name: load_csv(files["tracked_csv"])
    for video_name, files in VIDEOS.items()
    if files["tracked_csv"].is_file()
}
camera_results = {
    video_name: data
    for video_name, data in camera_results.items()
    if not data.empty and "Vehicle ID" in data.columns
}
camera_summaries = {
    video_name: summarize_camera(data)
    for video_name, data in camera_results.items()
}
has_tracking_results = bool(camera_results)
has_classification_results = any(
    "Vehicle Type" in data.columns for data in camera_results.values()
)

total_observations = (
    sum(summary["observations"] for summary in camera_summaries.values())
    if has_tracking_results
    else None
)
total_unique_vehicles = (
    sum(summary["unique_vehicles"] for summary in camera_summaries.values())
    if has_tracking_results
    else None
)
vehicle_type_counts = {
    vehicle_type: sum(
        summary[vehicle_type] for summary in camera_summaries.values()
    )
    for vehicle_type in VEHICLE_TYPES
}
average_vehicles_per_camera = (
    total_unique_vehicles / len(camera_summaries)
    if camera_summaries
    else None
)

matches = load_csv(MATCHING_FILE)
match_columns = {"Video A", "Vehicle A ID", "Video B", "Vehicle B ID", "Similarity"}
legacy_match_columns = {"Camera 1 ID", "Camera 2 ID", "Similarity"}
current_video_names = set(VIDEOS)
excluded_match_videos: set[str] = set()
matching_results = pd.DataFrame()
matched_vehicles: int | None = None

if not matches.empty and match_columns.issubset(matches.columns):
    match_video_names = set(matches["Video A"].dropna().astype(str))
    match_video_names.update(matches["Video B"].dropna().astype(str))
    excluded_match_videos = match_video_names - current_video_names
    in_scope = (
        matches["Video A"].astype("string").isin(current_video_names)
        & matches["Video B"].astype("string").isin(current_video_names)
    )
    matching_results = matches.loc[in_scope].copy()
    has_candidate = (
        matching_results["Vehicle B ID"].notna()
        & matching_results["Vehicle B ID"]
        .astype("string")
        .str.strip()
        .str.casefold()
        .ne("no candidate")
    )
    candidate_pairs = matching_results.loc[has_candidate].drop_duplicates(
        subset=["Video A", "Vehicle A ID", "Video B", "Vehicle B ID"]
    )
    matched_vehicles = len(candidate_pairs)
elif not matches.empty and legacy_match_columns.issubset(matches.columns):
    matching_results = matches.copy()
    has_candidate = (
        matching_results["Camera 2 ID"].notna()
        & matching_results["Camera 2 ID"]
        .astype("string")
        .str.strip()
        .str.casefold()
        .ne("no candidate")
    )
    matched_vehicles = int(has_candidate.sum())

st.header("Traffic analytics", icon=":material/dashboard:")

metric_help = {
    "Total Vehicles Detected": (
        "Distinct YOLO/ByteTrack vehicle track IDs from the available camera results. "
        "Each track is counted once per camera; IDs are not globally deduplicated."
    ),
    "Frame-Level Vehicle Observations": (
        "Total vehicle rows in the tracking results. A vehicle seen in multiple frames "
        "is counted once for each recorded frame."
    ),
    "Cross-Camera Matched Vehicles": (
        "Distinct appearance-match links in the existing matching results for current "
        "camera filenames. These are candidates, not confirmed identities."
    ),
    "Average Vehicles Per Camera": (
        "Average distinct local track IDs per camera with an available tracking result."
    ),
}
metric_specs = [
    (
        "Total Vehicles Detected",
        f"{total_unique_vehicles:,}" if total_unique_vehicles is not None else "—",
    ),
    (
        VEHICLE_TYPE_LABELS["car"],
        f"{vehicle_type_counts['car']:,}" if has_classification_results else "—",
    ),
    (
        VEHICLE_TYPE_LABELS["bus"],
        f"{vehicle_type_counts['bus']:,}" if has_classification_results else "—",
    ),
    (
        VEHICLE_TYPE_LABELS["truck"],
        f"{vehicle_type_counts['truck']:,}" if has_classification_results else "—",
    ),
    (
        "Frame-Level Vehicle Observations",
        f"{total_observations:,}" if total_observations is not None else "—",
    ),
    (
        "Cross-Camera Matched Vehicles",
        f"{matched_vehicles:,}" if matched_vehicles is not None else "—",
    ),
    (
        "Average Vehicles Per Camera",
        f"{average_vehicles_per_camera:,.1f}"
        if average_vehicles_per_camera is not None
        else "—",
    ),
]

for start in range(0, len(metric_specs), 2):
    metric_columns = st.columns(2, gap="medium")
    for column, (label, value) in zip(metric_columns, metric_specs[start:start + 2]):
        with column:
            st.metric(
                label,
                value,
                help=metric_help.get(label),
                border=True,
                height="stretch",
            )

if has_tracking_results:
    st.caption(
        f"Tracking results are available for {len(camera_results)} of {len(VIDEOS)} "
        "cameras. Vehicle classes use the most frequent label per local track ID."
    )
else:
    st.info("No saved tracking results are available for the current camera videos.")

report_rows = [
    {
        "Section": "Overall",
        "Metric": label,
        "Value": value,
        "Notes": metric_help.get(label, "Most frequent class label per local track ID."),
    }
    for label, value in metric_specs
]
for video_name, summary in camera_summaries.items():
    report_rows.append(
        {
            "Section": "Camera",
            "Metric": f"{video_name} — unique vehicles",
            "Value": summary["unique_vehicles"],
            "Notes": f"{summary['observations']:,} frame-level observations.",
        }
    )

st.download_button(
    "Download analytics report",
    data=pd.DataFrame(report_rows).to_csv(index=False),
    file_name="traffic_analytics_report.csv",
    mime="text/csv",
    icon=":material/download:",
)

st.header("Traffic activity and vehicle distribution", icon=":material/bar_chart:")
distribution_column, camera_activity_column = st.columns(2, gap="large")
with distribution_column.container(border=True):
    st.subheader("Vehicle distribution")
    distribution_data = pd.DataFrame(
        {
            "Vehicle type": [vehicle_type.title() for vehicle_type in VEHICLE_TYPES],
            "Tracked vehicles": [
                vehicle_type_counts[vehicle_type]
                for vehicle_type in VEHICLE_TYPES
            ],
        }
    )
    distribution_chart = (
        alt.Chart(distribution_data)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Vehicle type:N", title=None, sort=None),
            y=alt.Y("Tracked vehicles:Q", title="Unique local track IDs"),
            color=alt.Color("Vehicle type:N", legend=None),
            tooltip=["Vehicle type:N", "Tracked vehicles:Q"],
        )
        .properties(height=300)
    )
    if has_classification_results:
        st.altair_chart(
            distribution_chart,
            alt="Unique tracked vehicles by most frequent vehicle class",
        )
    else:
        st.info("Vehicle classification results are not available yet.")

with camera_activity_column.container(border=True):
    st.subheader("Vehicle volume by camera")
    st.caption(
        "Track counts are a traffic-volume proxy, not a calibrated road-density measure."
    )
    camera_activity = pd.DataFrame(
        [
            {"Camera": video_name, "Unique vehicles": summary["unique_vehicles"]}
            for video_name, summary in camera_summaries.items()
        ]
    )
    if not camera_activity.empty:
        activity_chart = (
            alt.Chart(camera_activity)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Camera:N", title=None),
                y=alt.Y("Unique vehicles:Q", title="Unique local track IDs"),
                color=alt.Color("Camera:N", legend=None),
                tooltip=["Camera:N", "Unique vehicles:Q"],
            )
            .properties(height=300)
        )
        st.altair_chart(
            activity_chart,
            alt="Unique tracked vehicles by camera",
        )
    else:
        st.info("Camera-level tracking results are not available yet.")

st.subheader("Traffic flow over time")
flow_cameras = st.multiselect(
    "Cameras",
    options=list(camera_results),
    default=list(camera_results),
    key="flow_cameras",
)
time_interval = st.selectbox(
    "Time interval",
    options=[1, 5, 10],
    index=0,
    format_func=lambda seconds: (
        f"{seconds} second" if seconds == 1 else f"{seconds} seconds"
    ),
    key="flow_interval",
)

flow_frames = []
for video_name in flow_cameras:
    data = camera_results[video_name]
    required_flow_columns = {"Vehicle ID", "Timestamp (s)"}
    if not required_flow_columns.issubset(data.columns):
        continue

    observations = data[["Vehicle ID", "Timestamp (s)"]].copy()
    observations["Timestamp (s)"] = pd.to_numeric(
        observations["Timestamp (s)"], errors="coerce"
    )
    observations = observations.dropna(subset=["Vehicle ID", "Timestamp (s)"])
    observations["Time (s)"] = (
        observations["Timestamp (s)"] // time_interval
    ).astype(int) * time_interval
    interval_counts = (
        observations.groupby("Time (s)")
        .size()
        .rename("Vehicle observations")
        .reset_index()
    )
    interval_counts["Camera"] = video_name
    flow_frames.append(interval_counts)

if flow_frames:
    flow_data = pd.concat(flow_frames, ignore_index=True)
    flow_chart = (
        alt.Chart(flow_data)
        .mark_line(point=True)
        .encode(
            x=alt.X("Time (s):Q", title="Elapsed time (seconds)"),
            y=alt.Y(
                "Vehicle observations:Q",
                title=f"Observations per {time_interval} seconds",
            ),
            color=alt.Color("Camera:N", title="Camera"),
            tooltip=[
                alt.Tooltip("Camera:N"),
                alt.Tooltip("Time (s):Q", format=".0f"),
                alt.Tooltip("Vehicle observations:Q", format=","),
            ],
        )
        .properties(height=360)
    )
    st.altair_chart(
        flow_chart,
        alt="Frame-level vehicle observations over time for selected cameras",
    )
else:
    st.info("Timestamped tracking results are not available for the selected cameras.")

st.header("Four-camera monitoring", icon=":material/videocam:")
camera_views = ["Original footage"]
if any(files["tracked_video"].is_file() for files in VIDEOS.values()):
    camera_views.append("Annotated tracking output")
camera_view = st.segmented_control(
    "Video view",
    options=camera_views,
    default=camera_views[0],
    key="camera_view",
)
camera_items = list(VIDEOS.items())
for start in range(0, len(camera_items), 2):
    video_group = camera_items[start:start + 2]
    video_columns = st.columns(len(video_group), gap="large")
    for column, (video_name, files) in zip(video_columns, video_group):
        with column.container(border=True):
            st.subheader(video_name)
            if camera_view == "Annotated tracking output":
                video_path = project_file(files["tracked_video"])
                alt_text = f"Annotated vehicle tracking output for {video_name}"
            else:
                video_path = project_file(files["video"])
                alt_text = f"Original traffic camera footage for {video_name}"

            if video_path.is_file():
                st.video(video_path, format="video/mp4", alt=alt_text)
            else:
                st.info(f"{camera_view} is not available for this camera.")

st.header("Cross-camera vehicle matching", icon=":material/compare_arrows:")
st.caption(
    "Appearance-based matches are candidate links, not confirmed identities or probabilities."
)
if excluded_match_videos:
    st.info(
        "Some matching records reference videos not currently in the camera list and "
        "are excluded from the dashboard summary: "
        + ", ".join(sorted(excluded_match_videos))
        + "."
    )

if not matching_results.empty:
    st.dataframe(
        matching_results,
        hide_index=True,
        alt="Appearance-based vehicle matching results for current cameras",
    )
elif not matches.empty and legacy_match_columns.issubset(matches.columns):
    st.caption("This legacy matching file does not identify source video names.")
    st.dataframe(
        matching_results,
        hide_index=True,
        alt="Legacy appearance-based vehicle matching results",
    )
elif len(VIDEOS) < 2:
    st.info("Add at least two input videos to compare vehicle appearances.")
else:
    st.info("No matching results are available for the current camera filenames.")
