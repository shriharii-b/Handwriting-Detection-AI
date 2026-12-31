import urllib.request
import numpy as np
import matplotlib.pyplot as plt

# Download MNIST dataset
url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"

urllib.request.urlretrieve(url, "mnist.npz")

# Load dataset
data = np.load("mnist.npz")

X_train = data["x_train"]
y_train = data["y_train"]

X_test = data["x_test"]
y_test = data["y_test"]

# Display dataset information
print("Training images:", X_train.shape)
print("Training labels:", y_train.shape)

print("Testing images:", X_test.shape)
print("Testing labels:", y_test.shape)

# Display one handwritten digit
# plt.imshow(X_train[0], cmap="gray")
# plt.title(f"Actual digit: {y_train[0]}")
# plt.axis("off")
# plt.show()

# print("\nFirst image pixel values:")
# print(X_train[0])

# print("\nActual digit:", y_train[0])

# print("\nMinimum pixel value:", X_train[0].min())
# print("Maximum pixel value:", X_train[0].max())


# Display 10 handwritten digits

# plt.figure(figsize=(12, 5))

# for i in range(10):
#     plt.subplot(2, 5, i + 1)

#     plt.imshow(X_train[i], cmap="gray")

#     plt.title(f"Label: {y_train[i]}")
#     plt.axis("off")

# plt.tight_layout()
# plt.show()

# Normalize training and testing images

X_train_normalized = X_train.astype(np.float32) / 255.0
X_test_normalized = X_test.astype(np.float32) / 255.0

# Check the results

# print("Original pixel value:", X_train[0][10][10])

# print("Normalized pixel value:",
#       X_train_normalized[0][10][10])

# print("Minimum normalized value:",
#       X_train_normalized.min())

# print("Maximum normalized value:",
#       X_train_normalized.max())

# Flatten images from 28x28 into 784 values

X_train_flat = X_train_normalized.reshape(60000, 784)
X_test_flat = X_test_normalized.reshape(10000, 784)

# Check dimensions

print("Original image shape:", X_train_normalized.shape)

print("Flattened training shape:", X_train_flat.shape)

print("Flattened testing shape:", X_test_flat.shape)

print("First image inputs:", X_train_flat[0])