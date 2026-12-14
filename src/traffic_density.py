
class TrafficDensity:

    def __init__(self):
        self.low_limit = 5
        self.medium_limit = 15

        self.signal_times = {
            "LOW": 20,
            "MEDIUM": 40,
            "HIGH": 60
        }

    def calculate_density(self, vehicle_count):

        if vehicle_count < 0:
            raise ValueError("Vehicle count cannot be negative")

        if vehicle_count <= self.low_limit:
            return "LOW"

        elif vehicle_count <= self.medium_limit:
            return "MEDIUM"

        else:
            return "HIGH"

    def get_signal_recommendation(self, density):

        return self.signal_times.get(density, 20)
