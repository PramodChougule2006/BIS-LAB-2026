#CuckooSearch
import numpy as np
import matplotlib.pyplot as plt

print("Name: Pramod Subhash Chougule\nUSN: 1BM24CS211\n")

# --------------------------------
# 1. PROJECT SETTINGS
# --------------------------------

n = 25                  # Number of nests
iterations = 100         # Number of iterations
pa = 0.25               # Probability of abandoning a nest

# Bengaluru latitude (approximate)
latitude = 13.0

# Annual fixed-panel approximation
target_tilt = latitude
target_azimuth = 180    # South-facing direction

# --------------------------------
# 2. ENERGY GENERATION MODEL
# --------------------------------

def solar_energy(x):

    tilt = x[0]
    azimuth = x[1]

    # Difference from ideal tilt
    tilt_diff = tilt - target_tilt

    # Difference from ideal direction
    azimuth_diff = abs(azimuth - target_azimuth)
    azimuth_diff = min(azimuth_diff, 360 - azimuth_diff)

    # Calculate energy score
    tilt_factor = np.exp(-0.5 * (tilt_diff / 25)**2)

    direction_factor = (
        0.5 + 0.5 * np.cos(np.radians(azimuth_diff))
    )

    energy = 1000 * tilt_factor * direction_factor

    return energy


# Cuckoo Search minimizes fitness
def fitness(x):
    return -solar_energy(x)


# --------------------------------
# 3. LEVY FLIGHT
# --------------------------------

def levy_flight():

    beta = 1.5

    sigma = (
        np.math.gamma(1 + beta)
        * np.sin(np.pi * beta / 2)
        /
        (
            np.math.gamma((1 + beta) / 2)
            * beta
            * 2**((beta - 1) / 2)
        )
    )**(1 / beta)

    u = np.random.normal(0, sigma, 2)
    v = np.random.normal(0, 1, 2)

    step = u / (np.abs(v)**(1 / beta))

    return step


# --------------------------------
# 4. INITIALIZE NESTS
# --------------------------------

nests = np.random.uniform(
    low=[0, 0],
    high=[60, 360],
    size=(n, 2)
)

best_history = []

# --------------------------------
# 5. CUCKOO SEARCH ALGORITHM
# --------------------------------

for iteration in range(iterations):

    for i in range(n):

        # Generate new solution using Levy flight
        step = levy_flight()

        new_solution = nests[i] + 0.01 * step * (
            nests[i] - nests[np.random.randint(n)]
        )

        # Keep values within valid limits
        new_solution[0] = np.clip(
            new_solution[0], 0, 60
        )

        new_solution[1] = new_solution[1] % 360

        # Select a random nest
        j = np.random.randint(n)

        # Replace if the new solution is better
        if fitness(new_solution) < fitness(nests[j]):
            nests[j] = new_solution

    # Abandon some nests and create new ones
    for i in range(n):

        if np.random.random() < pa:

            nests[i] = np.random.uniform(
                low=[0, 0],
                high=[60, 360]
            )

    # Find best nest
    best_index = np.argmin(
        [fitness(x) for x in nests]
    )

    best_solution = nests[best_index].copy()

    best_energy = solar_energy(best_solution)

    best_history.append(best_energy)

    if (iteration + 1) % 20 == 0:
        print(
           
            f"Iteration {iteration + 1}: "
            f"Energy = {best_energy:.2f}"
       )
       
   


# --------------------------------
# 6. FINAL RESULTS
# --------------------------------

print("\n----- OPTIMIZED SOLAR PANEL -----")

print("Best Tilt Angle:",
      round(best_solution[0], 2), "degrees")

print("Best Direction:",
      round(best_solution[1], 2), "degrees")

print("Maximum Energy Score:",
      round(best_energy, 2))


# --------------------------------
# 7. VISUALIZATION
# --------------------------------

plt.figure(figsize=(9, 5))

plt.plot(best_history, color="green")

plt.title("Cuckoo Search - Solar Panel Optimization")

plt.xlabel("Iterations")
plt.ylabel("Energy Score")

plt.grid(True)
plt.show()
