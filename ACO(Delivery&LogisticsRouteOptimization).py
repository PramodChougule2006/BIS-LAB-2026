import random

# Distances between 5 delivery locations
dist = [
    [0, 2, 5, 7, 6],
    [2, 0, 4, 3, 8],
    [5, 4, 0, 6, 2],
    [7, 3, 6, 0, 4],
    [6, 8, 2, 4, 0]
]

n = len(dist)
ants = 10
iterations = 100
alpha = 1       # Pheromone importance
beta = 2        # Distance importance
evaporation = 0.5

pheromone = [[1.0] * n for _ in range(n)]

def route_distance(route):
    return sum(
        dist[route[i]][route[(i + 1) % n]]
        for i in range(n)
    )

best_route = None
best_distance = float("inf")

for _ in range(iterations):
    routes = []

    for _ in range(ants):
        route = [random.randrange(n)]

        while len(route) < n:
            current = route[-1]
            unvisited = [
                city for city in range(n)
                if city not in route
            ]

            weights = [
                pheromone[current][city] ** alpha
                * (1 / dist[current][city]) ** beta
                for city in unvisited
            ]

            next_city = random.choices(
                unvisited, weights=weights
            )[0]
            route.append(next_city)

        length = route_distance(route)
        routes.append((route, length))

        if length < best_distance:
            best_route = route[:]
            best_distance = length

    # Evaporate old pheromones
    for i in range(n):
        for j in range(n):
            pheromone[i][j] *= (1 - evaporation)

    # Shorter routes deposit more pheromone
    for route, length in routes:
        deposit = 1 / length
        for i in range(n):
            a = route[i]
            b = route[(i + 1) % n]
            pheromone[a][b] += deposit
            pheromone[b][a] += deposit

print("Name: Pramod Subhash Chougule\nUSN: 1BM24CS211\n")
print("Best route:", best_route + [best_route[0]])
print("Shortest distance found:", best_distance)
