
import streamlit as st
import cv2
import os
import tempfile
import pandas as pd

from src.vehicle_detection import detect_vehicles
from src.vehicle_counting import VehicleCounter
from src.traffic_density import TrafficDensity


# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="AI Traffic Monitoring System",
    page_icon="🚦",
    layout="wide"
)

st.title("🚦 AI-Based Traffic Monitoring System")
st.caption(
    "Intelligent Vehicle Detection, Classification "
    "and Traffic Density Analysis"
)

st.divider()


# -----------------------------------
# INITIALIZE MODULES
# -----------------------------------

counter = VehicleCounter()
density_analyzer = TrafficDensity()


# -----------------------------------
# SIDEBAR
# -----------------------------------

st.sidebar.title("Traffic Monitoring")

st.sidebar.info(
    "Upload a traffic video to detect, "
    "track and classify vehicles."
)

uploaded_video = st.sidebar.file_uploader(
    "Upload Traffic Video",
    type=["mp4", "avi", "mov", "webm"]
)


# -----------------------------------
# VIDEO PROCESSING FUNCTION
# -----------------------------------

def process_video(video_path):

    os.makedirs("outputs", exist_ok=True)

    output_path = os.path.abspath(
        "outputs/dashboard_detected_traffic.mp4"
    )

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Unable to open input video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0:
        fps = 25

    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Invalid video dimensions.")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    out = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (width, height)
    )

    if not out.isOpened():
        cap.release()
        raise RuntimeError("Unable to create output video.")

    counter.reset()

    frame_count = 0
    total_detections = 0
    peak_detections = 0

    progress_bar = st.progress(0)
    status_text = st.empty()

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    final_stats = {
        "total": 0,
        "classes": counter.class_counts.copy()
    }

    try:

        while cap.isOpened():

            ret, frame = cap.read()

            if not ret:
                break

            # Detect and track vehicles
            processed_frame, detections = detect_vehicles(frame)

            # Update unique vehicle count
            stats = counter.update(detections)

            final_stats = stats

            # Current frame vehicle count
            current_count = len(detections)

            total_detections += current_count

            peak_detections = max(
                peak_detections,
                current_count
            )

            frame_count += 1

            # Save processed frame at original resolution
            out.write(processed_frame)

            # Update progress
            if frame_count % 10 == 0 or frame_count == total_frames:

                progress = min(
                    frame_count / total_frames,
                    1.0
                ) if total_frames > 0 else 0

                progress_bar.progress(progress)

                status_text.write(
                    f"Processing frame: {frame_count} "
                    f"/ {total_frames if total_frames > 0 else '?'}"
                )

    finally:

        cap.release()
        out.release()

    progress_bar.progress(1.0)
    status_text.success("Video processing completed!")

    if frame_count == 0:
        raise RuntimeError("No frames were processed.")

    average_detections = (
        total_detections / frame_count
    )

    # Calculate average traffic density
    density = density_analyzer.calculate_density(
        round(average_detections)
    )

    green_time = density_analyzer.get_signal_recommendation(
        density
    )

    return {
        "output_path": output_path,
        "total": final_stats["total"],
        "classes": final_stats["classes"],
        "density": density,
        "green_time": green_time,
        "average": average_detections,
        "peak": peak_detections,
        "frames": frame_count
    }


# -----------------------------------
# MAIN DASHBOARD
# -----------------------------------

if uploaded_video is not None:

    st.success(
        f"Video uploaded successfully: {uploaded_video.name}"
    )

    st.video(uploaded_video)

    if st.button(
        "🚀 Start Traffic Detection",
        type="primary",
        use_container_width=True
    ):

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        ) as temp_video:

            temp_video.write(uploaded_video.getvalue())
            input_path = temp_video.name

        try:

            with st.spinner(
                "YOLO is detecting and tracking vehicles..."
            ):

                results = process_video(input_path)

            st.session_state["traffic_results"] = results

        except Exception as e:

            st.error(f"Processing failed: {e}")

        finally:

            if os.path.exists(input_path):
                os.remove(input_path)


# -----------------------------------
# DISPLAY RESULTS
# -----------------------------------

if "traffic_results" in st.session_state:

    results = st.session_state["traffic_results"]

    st.divider()

    st.header("📊 Traffic Monitoring Dashboard")

    # Main metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Unique Tracked Vehicles",
        results["total"]
    )

    col2.metric(
        "Average Vehicles / Frame",
        f'{results["average"]:.1f}'
    )

    col3.metric(
        "Peak Vehicles / Frame",
        results["peak"]
    )

    col4.metric(
        "Processed Frames",
        results["frames"]
    )

    st.divider()

    # Vehicle classification
    st.subheader("🚗 Vehicle Classification")

    class_counts = results["classes"]

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("🚗 Cars", class_counts["Car"])
    c2.metric("🏍️ Motorcycles", class_counts["Motorcycle"])
    c3.metric("🚌 Buses", class_counts["Bus"])
    c4.metric("🚚 Trucks", class_counts["Truck"])
    c5.metric("🚲 Bicycles", class_counts["Bicycle"])

    st.divider()

    # Traffic density
    st.subheader("🚦 Traffic Analysis")

    density_col, signal_col = st.columns(2)

    with density_col:

        st.metric(
            "Traffic Density",
            results["density"]
        )

    with signal_col:

        st.metric(
            "Suggested Green Signal",
            f'{results["green_time"]} seconds'
        )

    st.caption(
        "Density is estimated from the average number "
        "of detected vehicles per frame. Signal timings "
        "are illustrative project recommendations, not "
        "real-world traffic control instructions."
    )

    st.divider()

    # Vehicle chart
    st.subheader("📈 Vehicle Distribution")

    chart_data = pd.DataFrame({
        "Vehicle": list(class_counts.keys()),
        "Count": list(class_counts.values())
    })

    st.bar_chart(
        chart_data,
        x="Vehicle",
        y="Count"
    )

    st.divider()

    # Processed video
    st.subheader("🎥 Processed Traffic Video")

    output_path = results["output_path"]

    if os.path.exists(output_path):

        st.video(output_path)

        with open(output_path, "rb") as video_file:

            st.download_button(
                label="⬇️ Download Processed Video",
                data=video_file.read(),
                file_name="detected_traffic.mp4",
                mime="video/mp4",
                use_container_width=True
            )

    st.success("Traffic analysis completed successfully!")

else:

    st.info(
        "Upload a traffic video using the sidebar "
        "and click Start Traffic Detection."
    )

    st.subheader("Project Features")

    col1, col2, col3 = st.columns(3)

    col1.info("🚗 Vehicle Detection\n\nYOLOv8 object detection")

    col2.info("📊 Vehicle Counting\n\nByteTrack vehicle tracking")

    col3.info("🚦 Traffic Analysis\n\nDensity and signal recommendations")
