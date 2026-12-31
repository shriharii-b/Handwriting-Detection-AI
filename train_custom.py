import numpy as np
import os
from model import NeuralNetwork

# 1. Check whether custom dataset exists
if not os.path.exists("custom_dataset.npz"):
    print("Custom dataset not found. Nothing to train.")
    exit()

# 2. Load custom dataset
custom_data = np.load("custom_dataset.npz")

X_custom = custom_data["images"]
y_custom = custom_data["labels"]

custom_data.close()

print("Custom samples:", len(X_custom))

# 3. Check minimum sample requirement
if len(X_custom) <= 10:
    print("Not enough samples!")
    print("At least 11 samples are required for training.")
    exit()

print("\nEnough samples found. Starting training...")


# 4. Load original MNIST data
data = np.load("mnist.npz")

X_train = data["x_train"].astype(np.float32) / 255.0
y_train = data["y_train"]

data.close()

X_train = X_train.reshape(-1, 784)

# Use a subset of MNIST to retain original knowledge
X_mnist = X_train[:5000]
y_mnist = y_train[:5000]


# 5. Combine datasets
X_combined = np.vstack((X_mnist, X_custom))
y_combined = np.concatenate((y_mnist, y_custom))

print("Total training samples:", len(X_combined))


# 6. Load previously trained model
model = NeuralNetwork()

saved = np.load("trained_model.npz")

model.W1 = saved["W1"]
model.b1 = saved["b1"]
model.W2 = saved["W2"]
model.b2 = saved["b2"]

completed_epochs = int(saved["completed_epochs"])

saved.close()


# 7. Training settings
epochs = 5
batch_size = 128
learning_rate = 0.01

print("\nCustom training started!")


# 8. Training loop
for epoch in range(epochs):

    indices = np.random.permutation(len(X_combined))

    X_shuffled = X_combined[indices]
    y_shuffled = y_combined[indices]

    total_loss = 0

    for start in range(0, len(X_shuffled), batch_size):

        X_batch = X_shuffled[start:start + batch_size]
        y_batch = y_shuffled[start:start + batch_size]

        m = len(X_batch)

        # Forward propagation
        Z1 = X_batch @ model.W1 + model.b1
        A1 = np.maximum(0, Z1)

        Z2 = A1 @ model.W2 + model.b2

        # Softmax
        Z2 = Z2 - np.max(Z2, axis=1, keepdims=True)

        exp_values = np.exp(Z2)
        predictions = exp_values / np.sum(
            exp_values, axis=1, keepdims=True
        )

        # One-hot encoding
        targets = np.zeros((m, 10))
        targets[np.arange(m), y_batch] = 1

        # Loss
        clipped = np.clip(predictions, 1e-12, 1.0)

        loss = -np.sum(targets * np.log(clipped)) / m
        total_loss += loss

        # Backpropagation
        dZ2 = (predictions - targets) / m

        dW2 = A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        dA1 = dZ2 @ model.W2.T
        dZ1 = dA1 * (Z1 > 0)

        dW1 = X_batch.T @ dZ1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        # Gradient descent
        model.W2 -= learning_rate * dW2
        model.b2 -= learning_rate * db2

        model.W1 -= learning_rate * dW1
        model.b1 -= learning_rate * db1

    completed_epochs += 1

    avg_loss = total_loss / (
        len(X_shuffled) // batch_size
        + (len(X_shuffled) % batch_size != 0)
    )

    print(
        f"Custom Epoch {epoch + 1}/{epochs} | "
        f"Loss: {avg_loss:.4f}"
    )


# 9. Save updated model
np.savez(
    "trained_model.npz",
    W1=model.W1,
    b1=model.b1,
    W2=model.W2,
    b2=model.b2,
    completed_epochs=completed_epochs
)

print("\nCustom training completed!")
print("Updated model saved successfully.")
print("Total completed epochs:", completed_epochs)