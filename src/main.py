
import cv2
import os

from vehicle_detection import detect_vehicles
from vehicle_counting import VehicleCounter
from traffic_density import TrafficDensity


def process_video(video_path, output_path, progress_callback=None):

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Unable to open uploaded video!")

    counter = VehicleCounter()
    density_analyzer = TrafficDensity()

    print("Traffic video loaded successfully!")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        fps = 25

    print("Video FPS:", fps)
    print("Video Width:", width)
    print("Video Height:", height)

    output_width = 1920
    output_height = 1080

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    out = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (output_width, output_height)
    )

    if not out.isOpened():
        cap.release()
        raise ValueError("Unable to create processed video!")

    frame_number = 0
    ambulance_ever_detected = False
    current_count = 0
    density = "LOW"
    green_time = 0

    try:

        while cap.isOpened():

            ret, frame = cap.read()

            if not ret:
                break

            frame_number += 1

            # Detect normal vehicles and ambulances
            processed_frame, detections = detect_vehicles(frame)

            # Update unique vehicle counts
            stats = counter.update(detections)

            current_count = len(detections)
            unique_count = stats["total"]

            class_counts = stats["classes"]

            car_count = class_counts["Car"]
            motorcycle_count = class_counts["Motorcycle"]
            bus_count = class_counts["Bus"]
            truck_count = class_counts["Truck"]
            bicycle_count = class_counts["Bicycle"]
            ambulance_count = class_counts["Ambulance"]

            ambulance_detected = any(
                detection["class"] == "Ambulance"
                for detection in detections
            )

            if ambulance_detected:
                ambulance_ever_detected = True

            # Traffic density
            density = density_analyzer.calculate_density(
                current_count
            )

            # Recommended green signal time
            green_time = density_analyzer.get_signal_recommendation(
                density
            )

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.4
            thickness = 3

            # Vehicle statistics overlay
            dashboard_lines = [
                (f"Current Vehicles: {current_count} | Unique: {unique_count}",
                 (0, 0, 255)),
                (f"Traffic Density: {density}", (255, 255, 0)),
                (f"Suggested Green Time: {green_time} seconds",
                 (255, 255, 255)),
                (f"Cars: {car_count}", (0, 255, 0)),
                (f"Motorcycles: {motorcycle_count}", (255, 0, 255)),
                (f"Buses: {bus_count}", (0, 165, 255)),
                (f"Trucks: {truck_count}", (255, 0, 0)),
                (f"Bicycles: {bicycle_count}", (255, 255, 0)),
                (f"Ambulances: {ambulance_count}", (0, 0, 255))
            ]

            y_position = 80

            for text, color in dashboard_lines:

                cv2.putText(
                    processed_frame,
                    text,
                    (40, y_position),
                    font,
                    font_scale,
                    color,
                    thickness,
                    cv2.LINE_AA
                )

                y_position += 70

            # Ambulance priority status
            priority_status = (
                "AMBULANCE PRIORITY: ACTIVE"
                if ambulance_detected
                else "AMBULANCE PRIORITY: NORMAL"
            )

            priority_color = (
                (0, 0, 255)
                if ambulance_detected
                else (0, 255, 0)
            )

            cv2.putText(
                processed_frame,
                priority_status,
                (40, y_position),
                font,
                font_scale,
                priority_color,
                thickness,
                cv2.LINE_AA
            )

            # Resize and save processed frame
            display_frame = cv2.resize(
                processed_frame,
                (output_width, output_height),
                interpolation=cv2.INTER_AREA
            )

            out.write(display_frame)

            # Report progress to Streamlit
            if progress_callback is not None and total_frames > 0:
                progress_callback(frame_number, total_frames)

    finally:
        cap.release()
        out.release()

    print("\nTraffic detection completed!")
    print("Output saved in:", output_path)
    print("Total unique vehicles:", len(counter.unique_vehicle_ids))

    # Return actual processing results
    return {
        "total_vehicles": len(counter.unique_vehicle_ids),
        "vehicle_counts": counter.class_counts.copy(),
        "current_vehicles": current_count,
        "ambulance_count": counter.class_counts["Ambulance"],
        "ambulance_detected": ambulance_ever_detected,
        "traffic_density": density,
        "green_time": green_time,
        "output_path": output_path,
        "total_frames": total_frames
    }


# Allow running this file directly for testing
if __name__ == "__main__":

    video_path = "data/videos/multiple_vehicles.mp4"
    output_path = "outputs/detected_traffic.mp4"

    results = process_video(video_path, output_path)

    print("\nFinal Results:")
    print(results)
