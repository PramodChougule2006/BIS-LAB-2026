import cv2
import numpy as np
import os

class ImageSegmentationGA:
    def __init__(self, image_path, pop_size=30, generations=40, mutation_rate=0.1, crossover_rate=0.8):
        """
        Initializes the Genetic Algorithm for Multi-Threshold Segmentation.
        Goal: Find 2 optimal thresholds (T1, T2) to segment an image into 3 classes.
        """
        # Load image in grayscale
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found at {image_path}. Please provide a valid path.")
       
        raw_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
       
        # Downscale for performance during optimization if the image is too large
        self.img = cv2.resize(raw_img, (256, 256)) if max(raw_img.shape) > 512 else raw_img
        self.pixels = self.img.flatten()
        self.total_pixels = self.pixels.size
       
        # Calculate histogram to speed up fitness calculation dramatically
        self.hist, _ = np.histogram(self.pixels, bins=256, range=(0, 256))
        self.hist = self.hist / self.total_pixels # Normalized histogram (probabilities)
       
        # GA Parameters
        self.pop_size = pop_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.chromosome_len = 2 # Finding 2 thresholds: [T1, T2]

    def initialize_population(self):
        """Generates a random initial population of sorted thresholds."""
        population = []
        for _ in range(self.pop_size):
            # Generate 2 distinct random thresholds between 1 and 254
            chrom = np.random.choice(range(1, 255), size=self.chromosome_len, replace=False)
            chrom.sort()
            population.append(chrom)
        return np.array(population)

    def fitness_function(self, chromosome):
        """
        Evaluates a chromosome using Otsu's Between-Class Variance criterion.
        We want to MAXIMIZE the variance between the segmented classes.
        """
        t1, t2 = chromosome[0], chromosome[1]
       
        # Class probabilities (w)
        w0 = np.sum(self.hist[:t1])
        w1 = np.sum(self.hist[t1:t2])
        w2 = np.sum(self.hist[t2:])
       
        # Guard against zero division
        if w0 == 0 or w1 == 0 or w2 == 0:
            return 0
           
        # Class means (mu)
        # Intensity levels
        intensities = np.arange(256)
       
        mu0 = np.sum(intensities[:t1] * self.hist[:t1]) / w0
        mu1 = np.sum(intensities[t1:t2] * self.hist[t1:t2]) / w1
        mu2 = np.sum(intensities[t2:] * self.hist[t2:]) / w2
       
        # Global mean
        mu_total = w0*mu0 + w1*mu1 + w2*mu2
       
        # Calculate Between-Class Variance
        between_class_variance = (w0 * (mu0 - mu_total)**2 +
                                  w1 * (mu1 - mu_total)**2 +
                                  w2 * (mu2 - mu_total)**2)
        return between_class_variance

    def select_parents(self, population, fitnesses):
        """Applies Tournament Selection to choose a parent chromosome."""
        tournament_size = 3
        selected_indices = np.random.choice(len(population), tournament_size, replace=False)
        best_index = selected_indices[np.argmax(fitnesses[selected_indices])]
        return population[best_index].copy()

    def crossover(self, parent1, parent2):
        """Applies uniform crossover between two parents."""
        if np.random.rand() < self.crossover_rate:
            # Swap one of the thresholds randomly
            child1 = np.array([parent1[0], parent2[1]])
            child2 = np.array([parent2[0], parent1[1]])
            child1.sort()
            child2.sort()
            return child1, child2
        return parent1.copy(), parent2.copy()

    def mutate(self, chromosome):
        """Mutates genes by adding a small random constraint shift."""
        for i in range(self.chromosome_len):
            if np.random.rand() < self.mutation_rate:
                # Shift threshold by a small random step [-10, 10]
                shift = np.random.randint(-10, 11)
                chromosome[i] = np.clip(chromosome[i] + shift, 1, 254)
        chromosome.sort()
        return chromosome

    def run(self):
        """Executes the Genetic Algorithm optimization loop."""
        population = self.initialize_population()
        best_chromosome = None
        best_fitness = -1
       
        print(f"Starting GA Optimization over {self.generations} generations...")
       
        for generation in range(self.generations):
            # 1. Evaluate fitness for everyone
            fitnesses = np.array([self.fitness_function(chrom) for chrom in population])
           
            # Keep track of the best global solution (Elitism)
            max_fit_idx = np.argmax(fitnesses)
            if fitnesses[max_fit_idx] > best_fitness:
                best_fitness = fitnesses[max_fit_idx]
                best_chromosome = population[max_fit_idx].copy()
           
            # 2. Build the next generation
            next_generation = []
           
            # Keep the top solution automatically (1-individual Elitism)
            next_generation.append(best_chromosome.copy())
           
            while len(next_generation) < self.pop_size:
                # Selection
                p1 = self.select_parents(population, fitnesses)
                p2 = self.select_parents(population, fitnesses)
               
                # Crossover
                c1, c2 = self.crossover(p1, p2)
               
                # Mutation
                c1 = self.mutate(c1)
                c2 = self.mutate(c2)
               
                next_generation.append(c1)
                if len(next_generation) < self.pop_size:
                    next_generation.append(c2)
           
            population = np.array(next_generation)
           
            if (generation + 1) % 10 == 0 or generation == 0:
                print(f"Generation {generation+1}/{self.generations} | Best Thresholds: {best_chromosome} | Max Variance: {best_fitness:.2f}")
               
        return best_chromosome

    def apply_segmentation(self, original_image_path, best_thresholds):
        """Applies the optimized thresholds to segment and save the final image."""
        img = cv2.imread(original_image_path, cv2.IMREAD_GRAYSCALE)
        t1, t2 = best_thresholds
       
        # Create a blank canvas for the output image
        segmented_img = np.zeros_like(img)
       
        # Segment into 3 distinct grayscale tones (0, 127, 255)
        segmented_img[img < t1] = 0
        segmented_img[(img >= t1) & (img < t2)] = 127
        segmented_img[img >= t2] = 255
       
        # Save output images
        cv2.imwrite('segmented_output.jpg', segmented_img)
        print("\nOptimization Complete!")
        print(f"Optimal Threshold 1: {t1}")
        print(f"Optimal Threshold 2: {t2}")
        print("Result saved successfully as 'segmented_output.jpg'.")

# --- Execution Block ---
if __name__ == "__main__":
    print("Name: Pramod Subhash Chougule\nUSN: 1BM24CS211\n")
    # Create a dummy image for verification if you don't have one ready
    dummy_path = 'sample_image.jpg'
    if not os.path.exists(dummy_path):
        print(f"Creating a sample synthetic image '{dummy_path}' for testing...")
        # Create a gradient image with a circle inside to test segmentation
        synthetic_img = np.zeros((400, 400), dtype=np.uint8)
        cv2.circle(synthetic_img, (200, 200), 100, 180, -1)
        cv2.circle(synthetic_img, (200, 200), 40, 255, -1)
        # Add slight noise
        noise = np.random.normal(0, 15, synthetic_img.shape).astype(np.uint8)
        synthetic_img = cv2.add(synthetic_img, noise)
        cv2.imwrite(dummy_path, synthetic_img)

    # Initialize and execute GA
    ga_processor = ImageSegmentationGA(image_path=dummy_path, pop_size=40, generations=30)
    best_thresh = ga_processor.run()
    ga_processor.apply_segmentation(dummy_path, best_thresh)
