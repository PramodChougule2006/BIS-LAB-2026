import numpy as np
print("Name: Pramod Subhash Chougule\nUSN: 1BM24CS211\n")
# ---------------------------------------
# SMART IRRIGATION USING GWO
# ---------------------------------------

# Environmental input parameters
soil_moisture = 18       # Current soil moisture (%)
temperature = 32         # Temperature (C)
humidity = 45            # Relative humidity (%)

# Desired soil moisture calculation
target_moisture = (
    30 + 0.15 * (temperature - 25)
    - 0.05 * (humidity - 60)
)
# Irrigation limits (mm)
lower_bound = 0
upper_bound = 40

# GWO parameters
number_of_wolves = 10
maximum_iterations = 50

# Each wolf represents an irrigation quantity
np.random.seed(42)

wolves = np.random.uniform(
    lower_bound,
    upper_bound,
    number_of_wolves
)

# ---------------------------------------
# FITNESS FUNCTION
# ---------------------------------------

def fitness(water):

    # Estimate soil moisture after irrigation
    new_moisture = min(
        100,
        soil_moisture + 0.5 * water
    )

    # Calculate fitness
    error = new_moisture - target_moisture

    score = 5 * (error ** 2) + 0.02 * water

    return score

# ---------------------------------------
# GREY WOLF OPTIMIZATION
# ---------------------------------------

for iteration in range(maximum_iterations):

    # Evaluate fitness of all wolves
    scores = np.array([fitness(w) for w in wolves])
    # Identify alpha, beta and delta wolves
    sorted_indices = np.argsort(scores)

    alpha = wolves[sorted_indices[0]]
    beta = wolves[sorted_indices[1]]
    delta = wolves[sorted_indices[2]]

    # Linearly decrease a from 2 to 0
    a = 2 - iteration * (2 / maximum_iterations)

    # Update each wolf position
    for i in range(number_of_wolves):

        X = wolves[i]

        # Alpha wolf influence
        r1, r2 = np.random.random(2)
        A1 = 2 * a * r1 - a
        C1 = 2 * r2
        D_alpha = abs(C1 * alpha - X)
        X1 = alpha - A1 * D_alpha

        # Beta wolf influence
        r1, r2 = np.random.random(2)
        A2 = 2 * a * r1 - a
        C2 = 2 * r2
        D_beta = abs(C2 * beta - X)
        X2 = beta - A2 * D_beta

        # Delta wolf influence
        r1, r2 = np.random.random(2)
        A3 = 2 * a * r1 - a
        C3 = 2 * r2
        D_delta = abs(C3 * delta - X)
        X3 = delta - A3 * D_delta

        # New position of wolf
        wolves[i] = (X1 + X2 + X3) / 3

        # Keep irrigation quantity within limits
        wolves[i] = np.clip(
            wolves[i],
            lower_bound,
            upper_bound
        )

# ---------------------------------------
# FINAL OPTIMAL SOLUTION
# ---------------------------------------

final_scores = np.array([fitness(w) for w in wolves])

best_index = np.argmin(final_scores)

optimal_water = wolves[best_index]

predicted_moisture = min(
    100,
    soil_moisture + 0.5 * optimal_water
)

print("\nSMART IRRIGATION RESULTS")
print("-----------------------------")

print("Current Soil Moisture:",
      soil_moisture, "%")

print("Temperature:",
      temperature, "C")

print("Humidity:",
      humidity, "%")

print("Desired Soil Moisture:",
      round(target_moisture, 2), "%")

print("Optimal Irrigation Quantity:",
      round(optimal_water, 2), "mm")

print("Predicted Soil Moisture:",
      round(predicted_moisture, 2), "%")

print("Final Fitness Value:",
      round(final_scores[best_index], 4))
