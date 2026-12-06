import numpy as np

print("Name: Pramod Subhash Chougule\nUSN: 1BM24CS211\n")

# Air Pollution Monitoring using PSO

# Coordinates of pollution sources
pollution_sources = np.array([
    [10, 20],
    [20, 40],
    [40, 30],
    [50, 60],
    [70, 50]
], dtype=float)

# PSO parameters
num_particles = 30
max_iterations = 100
w = 0.7
c1 = 1.5
c2 = 1.5

lower_bound = 0
upper_bound = 100

# Initialize particle positions and velocities
positions = np.random.uniform(
    lower_bound, upper_bound, (num_particles, 2)
)

velocities = np.random.uniform(
    -5, 5, (num_particles, 2)
)

# Objective function
# Minimize the sum of squared distances
def objective(position):
    distances = np.sum(
        (pollution_sources - position) ** 2,
        axis=1
    )
    return np.sum(distances)

# Initialize personal best positions
pbest_positions = positions.copy()
pbest_scores = np.array([
    objective(p) for p in positions
])

# Initialize global best position
best_index = np.argmin(pbest_scores)
gbest_position = pbest_positions[best_index].copy()
gbest_score = pbest_scores[best_index]

# Run PSO
for iteration in range(max_iterations):

    for i in range(num_particles):

        r1 = np.random.rand(2)
        r2 = np.random.rand(2)

        # Update velocity
        velocities[i] = (
            w * velocities[i]
            + c1 * r1 * (
                pbest_positions[i] - positions[i]
            )
            + c2 * r2 * (
                gbest_position - positions[i]
            )
        )

        # Update position
        positions[i] += velocities[i]

        # Keep particles inside the search area
        positions[i] = np.clip(
            positions[i], lower_bound, upper_bound
        )

        # Calculate fitness
        score = objective(positions[i])

        # Update personal best
        if score < pbest_scores[i]:
            pbest_scores[i] = score
            pbest_positions[i] = positions[i].copy()

    # Update global best
    best_index = np.argmin(pbest_scores)

    if pbest_scores[best_index] < gbest_score:
        gbest_score = pbest_scores[best_index]
        gbest_position = pbest_positions[best_index].copy()

    if (iteration + 1) % 20 == 0:
        print(
            "Iteration:", iteration + 1,
            "| Best objective value:", round(gbest_score, 4)
        )

# Display final results
print("\n----- FINAL RESULTS -----")
print("Optimal monitoring station location:")
print("X coordinate:", round(gbest_position[0], 2))
print("Y coordinate:", round(gbest_position[1], 2))
print("Minimum objective value:", round(gbest_score, 2))

print("\nPollution source coordinates:")
for source in pollution_sources:
    print(source)
