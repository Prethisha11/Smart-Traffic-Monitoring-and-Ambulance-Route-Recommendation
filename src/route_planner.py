
import requests

# OpenStreetMap services
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"

OVERPASS_URL = "https://overpass-api.de/api/interpreter"

OSRM_URL = "https://router.project-osrm.org/route/v1/driving"

HEADERS = {
    "User-Agent": "SmartTrafficMonitoringProject/1.0"
}


# --------------------------------------------------
# 1. FIND AMBULANCE LOCATION
# --------------------------------------------------

def get_location_coordinates(location):

    params = {
        "q": location,
        "format": "json",
        "limit": 1
    }

    response = requests.get(
        NOMINATIM_URL,
        params=params,
        headers=HEADERS,
        timeout=20
    )

    response.raise_for_status()

    data = response.json()

    if not data:
        raise ValueError("Location not found. Please enter a valid location.")

    return {
        "latitude": float(data[0]["lat"]),
        "longitude": float(data[0]["lon"]),
        "display_name": data[0]["display_name"]
    }


# --------------------------------------------------
# 2. FIND NEARBY HOSPITALS
# --------------------------------------------------

def find_nearby_hospitals(latitude, longitude, radius=15000):

    query = f"""
    [out:json][timeout:25];
    (
      node["amenity"="hospital"](around:{radius},{latitude},{longitude});
      way["amenity"="hospital"](around:{radius},{latitude},{longitude});
      relation["amenity"="hospital"](around:{radius},{latitude},{longitude});
    );
    out center tags;
    """

    response = requests.post(
        OVERPASS_URL,
        data={"data": query},
        headers=HEADERS,
        timeout=45
    )

    response.raise_for_status()

    data = response.json()

    hospitals = []

    for item in data.get("elements", []):

        tags = item.get("tags", {})

        name = tags.get("name")

        if not name:
            continue

        if "lat" in item and "lon" in item:

            hospital_lat = item["lat"]
            hospital_lon = item["lon"]

        elif "center" in item:

            hospital_lat = item["center"]["lat"]
            hospital_lon = item["center"]["lon"]

        else:
            continue

        address_parts = [
            tags.get("addr:street"),
            tags.get("addr:city")
        ]

        address = ", ".join(
            part for part in address_parts if part
        )

        hospitals.append({
            "name": name,
            "latitude": float(hospital_lat),
            "longitude": float(hospital_lon),
            "address": address or "Address not available"
        })

    # Remove duplicate hospitals
    unique_hospitals = {}

    for hospital in hospitals:

        key = (
            hospital["name"],
            round(hospital["latitude"], 5),
            round(hospital["longitude"], 5)
        )

        unique_hospitals[key] = hospital

    return list(unique_hospitals.values())


# --------------------------------------------------
# 3. CALCULATE DRIVING ROUTE
# --------------------------------------------------

def get_ambulance_route(
    start_lat,
    start_lon,
    hospital_lat,
    hospital_lon
):

    coordinates = (
        f"{start_lon},{start_lat};"
        f"{hospital_lon},{hospital_lat}"
    )

    url = f"{OSRM_URL}/{coordinates}"

    params = {
        "overview": "full",
        "geometries": "geojson",
        "steps": "true"
    }

    response = requests.get(
        url,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    data = response.json()

    if data.get("code") != "Ok" or not data.get("routes"):
        raise ValueError("Unable to calculate a driving route.")

    route = data["routes"][0]

    distance_km = route["distance"] / 1000

    duration_minutes = route["duration"] / 60

    route_coordinates = route["geometry"]["coordinates"]

    instructions = []

    for leg in route.get("legs", []):

        for step in leg.get("steps", []):

            maneuver = step.get("maneuver", {})

            instructions.append({
                "instruction": (
                    maneuver.get("type", "Continue").replace("_", " ").title()
                    + " "
                    + maneuver.get("modifier", "")
                ).strip(),
                "road": step.get("name") or "Unnamed road",
                "distance_km": round(
                    step.get("distance", 0) / 1000, 2
                )
            })

    return {
        "distance_km": round(distance_km, 2),
        "duration_minutes": round(duration_minutes, 1),
        "coordinates": route_coordinates,
        "instructions": instructions
    }
