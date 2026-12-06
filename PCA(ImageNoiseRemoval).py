import numpy as np
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view
print("Name: Pramod Subhash Chougule\nUSN: 1BM24CS211\n")

# Step 1: Create a simple image
image = np.zeros((100, 100))
image[25:75, 25:75] = 255

# Step 2: Add random noise
noisy = image.copy()
rng = np.random.default_rng(42)

noise = rng.random((100, 100))

noisy[noise < 0.05] = 255
noisy[(noise >= 0.05) & (noise < 0.10)] = 0

# Step 3: Apply Parallel Cellular Algorithm
# Each pixel checks its 8 neighbors

padded = np.pad(noisy, 1, mode="edge")

# Get all 3x3 neighborhoods
windows = sliding_window_view(padded, (3, 3))

# Update all pixels simultaneously
cleaned = np.median(
    windows,
    axis=(-1, -2)
)

# Step 4: Display results
print("Parallel Cellular Algorithm Completed!")

plt.figure(figsize=(10, 4))

plt.subplot(1, 3, 1)
plt.imshow(image, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(noisy, cmap="gray")
plt.title("Noisy Image")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(cleaned, cmap="gray")
plt.title("Cleaned Image")
plt.axis("off")

plt.tight_layout()
plt.show()
