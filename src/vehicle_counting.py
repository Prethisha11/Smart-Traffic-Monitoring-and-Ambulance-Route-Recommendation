
class VehicleCounter:

    def __init__(self):

        self.unique_vehicle_ids = set()

        self.class_counts = {
            "Car": 0,
            "Motorcycle": 0,
            "Bus": 0,
            "Truck": 0,
            "Bicycle": 0,
            "Ambulance": 0
        }

        self.total_new_vehicles = 0

    def update(self, detections):

        new_vehicles = 0

        for vehicle in detections:

            track_id = vehicle.get("id")
            vehicle_type = vehicle.get("class")

            if track_id is None or track_id < 0:
                continue

            if vehicle_type not in self.class_counts:
                continue

            # Prevent ID collisions between separate models
            unique_key = (vehicle_type, track_id)

            if unique_key not in self.unique_vehicle_ids:

                self.unique_vehicle_ids.add(unique_key)

                self.class_counts[vehicle_type] += 1

                new_vehicles += 1

        self.total_new_vehicles += new_vehicles

        return {
            "total": len(self.unique_vehicle_ids),
            "new": new_vehicles,
            "classes": self.class_counts.copy()
        }

    def reset(self):

        self.unique_vehicle_ids.clear()

        for vehicle_type in self.class_counts:
            self.class_counts[vehicle_type] = 0

        self.total_new_vehicles = 0
