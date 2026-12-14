
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import folium
from streamlit_folium import st_folium

# --------------------------------------------------
# PROJECT PATHS AND IMPORTS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
SRC_DIR = PROJECT_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

from main import process_video

from route_planner import (
    get_location_coordinates,
    find_nearby_hospitals,
    get_ambulance_route
)

OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Smart Traffic Monitoring",
    page_icon="🚦",
    layout="wide"
)

# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "results": None,
    "processed_video": None,
    "ambulance_location": None,
    "hospitals": [],
    "selected_route": None,
    "selected_hospital": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #111c30;
}

h1, h2, h3 {
    color: #ffffff;
}

.stButton button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
}

.stButton button:hover {
    background-color: #1d4ed8;
    color: white;
}

.metric-card {
    background-color: #17243a;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #263b59;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("🚦 Smart Traffic Monitoring")
st.sidebar.caption("Traffic and Emergency Monitoring")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Analyze a Video",
        "Traffic Report",
        "Emergency Vehicles",
        "Ambulance Route Planner"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Smart Traffic Monitoring System")

# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

if page == "Home":

    st.caption("INTELLIGENT TRANSPORTATION SYSTEM")
    st.title("🚦 Traffic Monitoring Control Center")

    st.write(
        "Monitor traffic, understand road conditions, "
        "and plan suggested ambulance routes."
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🚗 Traffic Monitoring")
        st.write(
            "Upload a traffic recording to count vehicles, "
            "identify vehicle types, and understand traffic levels."
        )

    with col2:
        st.markdown("### 🚑 Ambulance Assistance")
        st.write(
            "Identify ambulances in traffic recordings and "
            "find suggested routes to nearby hospitals."
        )

    st.divider()

    if st.session_state.results:

        results = st.session_state.results

        st.subheader("Latest Traffic Summary")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Vehicles Counted",
            results.get("total_vehicles", 0)
        )

        c2.metric(
            "Ambulances Found",
            results.get("ambulance_count", 0)
        )

        c3.metric(
            "Traffic Level",
            results.get("traffic_density", "Unknown")
        )

    else:
        st.info(
            "Start by opening 'Analyze a Video' "
            "and uploading a traffic recording."
        )

# --------------------------------------------------
# ANALYZE VIDEO PAGE
# --------------------------------------------------

elif page == "Analyze a Video":

    st.title("🎥 Analyze a Traffic Video")

    st.write(
        "Upload a traffic recording to identify vehicles "
        "and ambulances."
    )

    uploaded_file = st.file_uploader(
        "Choose a traffic video",
        type=["mp4", "avi", "mov", "mkv"]
    )

    if uploaded_file is not None:

        st.video(uploaded_file)

        if st.button("Analyze My Video", use_container_width=True):

            input_path = PROJECT_DIR / uploaded_file.name
            output_path = OUTPUT_DIR / "dashboard_processed.mp4"

            try:
                with open(input_path, "wb") as file:
                    file.write(uploaded_file.getbuffer())

                with st.spinner(
                    "Analyzing your video. Please wait..."
                ):

                    results = process_video(
                        str(input_path),
                        str(output_path)
                    )

                st.session_state.results = results
                st.session_state.processed_video = str(output_path)

                st.success("Video analysis completed!")

            except Exception as error:
                st.error(f"Unable to analyze the video: {error}")

    if st.session_state.results:

        results = st.session_state.results

        st.divider()
        st.subheader("Your Analysis Results")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Vehicles Counted",
            results.get("total_vehicles", 0)
        )

        c2.metric(
            "Ambulances Found",
            results.get("ambulance_count", 0)
        )

        c3.metric(
            "Traffic Level",
            results.get("traffic_density", "Unknown")
        )

        c4.metric(
            "Recommended Green Time",
            f"{results.get('green_time', 0)} sec"
        )

        processed_video = st.session_state.processed_video

        if processed_video and Path(processed_video).exists():

            st.subheader("Processed Traffic Video")

            st.video(processed_video)

            with open(processed_video, "rb") as video_file:

                st.download_button(
                    "Download Analyzed Video",
                    data=video_file,
                    file_name="detected_traffic.mp4",
                    mime="video/mp4"
                )

# --------------------------------------------------
# TRAFFIC REPORT PAGE
# --------------------------------------------------

elif page == "Traffic Report":

    st.title("📊 Your Traffic Report")

    if not st.session_state.results:

        st.warning(
            "Please analyze a traffic video first "
            "to view the traffic report."
        )

    else:

        results = st.session_state.results

        vehicle_counts = results.get("vehicle_counts", {})

        st.subheader("Vehicle Statistics")

        df = pd.DataFrame(
            list(vehicle_counts.items()),
            columns=["Vehicle Type", "Count"]
        )

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Total Vehicles",
                results.get("total_vehicles", 0)
            )

            st.metric(
                "Current Vehicles",
                results.get("current_vehicles", 0)
            )

            st.metric(
                "Traffic Level",
                results.get("traffic_density", "Unknown")
            )

        with col2:

            st.metric(
                "Ambulances Found",
                results.get("ambulance_count", 0)
            )

            st.metric(
                "Recommended Green Time",
                f"{results.get('green_time', 0)} seconds"
            )

        st.divider()

        st.subheader("Vehicle Count Chart")

        if not df.empty:

            fig = px.bar(
                df,
                x="Vehicle Type",
                y="Count",
                color="Vehicle Type",
                title="Vehicles Identified"
            )

            st.plotly_chart(fig, use_container_width=True)

            fig2 = px.pie(
                df,
                names="Vehicle Type",
                values="Count",
                title="Vehicle Distribution"
            )

            st.plotly_chart(fig2, use_container_width=True)

            st.subheader("Detailed Vehicle Counts")
            st.dataframe(df, use_container_width=True)

# --------------------------------------------------
# EMERGENCY VEHICLES PAGE
# --------------------------------------------------

elif page == "Emergency Vehicles":

    st.title("🚑 Emergency Vehicle Monitoring")

    if not st.session_state.results:

        st.info(
            "Analyze a traffic video to view ambulance information."
        )

    else:

        results = st.session_state.results

        ambulance_count = results.get("ambulance_count", 0)
        ambulance_detected = results.get(
            "ambulance_detected", False
        )

        st.subheader("Ambulance Status")

        if ambulance_detected:

            st.success("🚑 Ambulance detected in the recording!")

        else:

            st.info("No ambulance was detected in the recording.")

        c1, c2 = st.columns(2)

        c1.metric(
            "Ambulances Found",
            ambulance_count
        )

        c2.metric(
            "Traffic Level",
            results.get("traffic_density", "Unknown")
        )

        st.divider()

        st.subheader("Traffic Signal Recommendation")

        st.metric(
            "Recommended Green Time",
            f"{results.get('green_time', 0)} seconds"
        )

        st.caption(
            "This is an analytical recommendation only. "
            "It does not control real traffic signals."
        )

        st.info(
            "To plan a suggested hospital route, "
            "open the Ambulance Route Planner page."
        )

# --------------------------------------------------
# AMBULANCE ROUTE PLANNER PAGE
# --------------------------------------------------

elif page == "Ambulance Route Planner":

    st.title("🚑 Ambulance Route Planner")

    st.write(
        "Enter the ambulance's current location to find nearby "
        "hospitals and a suggested driving route."
    )

    st.warning(
        "Enter the ambulance's actual current location. "
        "The location is not automatically obtained from the video."
    )

    st.subheader("1. Ambulance Location")

    location_input = st.text_input(
        "Enter current location",
        placeholder="Example: Chennai Central Railway Station, Chennai, India"
    )

    if st.button("Find Nearby Hospitals", use_container_width=True):

        if not location_input.strip():

            st.error("Please enter the ambulance location.")

        else:

            try:

                with st.spinner("Finding your location..."):

                    location = get_location_coordinates(
                        location_input.strip()
                    )

                st.session_state.ambulance_location = location
                st.session_state.hospitals = []
                st.session_state.selected_route = None
                st.session_state.selected_hospital = None

                with st.spinner("Searching for nearby hospitals..."):

                    hospitals = find_nearby_hospitals(
                        location["latitude"],
                        location["longitude"],
                        radius=15000
                    )

                st.session_state.hospitals = hospitals

                if hospitals:
                    st.success(
                        f"Found {len(hospitals)} nearby hospitals."
                    )
                else:
                    st.warning(
                        "No hospitals found nearby. "
                        "Try entering a more specific location."
                    )

            except Exception as error:

                st.error(
                    f"Unable to find the location or hospitals: {error}"
                )

    # ----------------------------------------------
    # SHOW LOCATION AND HOSPITALS
    # ----------------------------------------------

    location = st.session_state.ambulance_location
    hospitals = st.session_state.hospitals

    if location:

        st.success(
            f"Ambulance location: {location['display_name']}"
        )

    if location and hospitals:

        st.divider()

        st.subheader("2. Choose Destination Hospital")

        hospital_options = [
            f"{hospital['name']} - {hospital['address']}"
            for hospital in hospitals
        ]

        selected_index = st.selectbox(
            "Select a hospital",
            options=range(len(hospital_options)),
            format_func=lambda index: hospital_options[index]
        )

        if st.button(
            "Show Suggested Route",
            use_container_width=True
        ):

            hospital = hospitals[selected_index]

            try:

                with st.spinner("Calculating suggested route..."):

                    route = get_ambulance_route(
                        location["latitude"],
                        location["longitude"],
                        hospital["latitude"],
                        hospital["longitude"]
                    )

                st.session_state.selected_route = route
                st.session_state.selected_hospital = hospital

                st.success("Suggested route calculated!")

            except Exception as error:

                st.error(
                    f"Unable to calculate the route: {error}"
                )

    # ----------------------------------------------
    # DISPLAY ROUTE
    # ----------------------------------------------

    route = st.session_state.selected_route
    hospital = st.session_state.selected_hospital

    if location and route and hospital:

        st.divider()

        st.subheader("3. Suggested Ambulance Route")

        c1, c2 = st.columns(2)

        c1.metric(
            "Estimated Distance",
            f"{route['distance_km']} km"
        )

        c2.metric(
            "Estimated Travel Time",
            f"{route['duration_minutes']} minutes"
        )

        st.write(f"**Destination:** {hospital['name']}")

        # Folium map

        route_map = folium.Map(
            location=[
                location["latitude"],
                location["longitude"]
            ],
            zoom_start=13
        )

        folium.Marker(
            [
                location["latitude"],
                location["longitude"]
            ],
            popup="Ambulance Starting Location",
            tooltip="Ambulance",
            icon=folium.Icon(color="red", icon="ambulance")
        ).add_to(route_map)

        folium.Marker(
            [
                hospital["latitude"],
                hospital["longitude"]
            ],
            popup=hospital["name"],
            tooltip="Destination Hospital",
            icon=folium.Icon(color="green", icon="plus-sign")
        ).add_to(route_map)

        map_coordinates = [
            (latitude, longitude)
            for longitude, latitude in route["coordinates"]
        ]

        folium.PolyLine(
            locations=map_coordinates,
            color="blue",
            weight=6,
            opacity=0.8,
            tooltip="Suggested Driving Route"
        ).add_to(route_map)

        st_folium(
            route_map,
            use_container_width=True,
            height=500
        )

        st.subheader("Driving Directions")

        instructions = route.get("instructions", [])

        if instructions:

            for index, step in enumerate(instructions, start=1):

                st.write(
                    f"**{index}. {step['instruction']}** — "
                    f"{step['road']} "
                    f"({step['distance_km']} km)"
                )

        else:

            st.info("Detailed directions are not available.")

        st.caption(
            "Route and travel time are estimates from public map "
            "services. They do not account for live traffic, road "
            "closures, or emergency vehicle priority. Confirm the "
            "route with the driver and official navigation services."
        )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.sidebar.divider()
st.sidebar.caption("Smart Traffic Monitoring Project")
st.sidebar.caption("Traffic Analysis | Ambulance Assistance")
