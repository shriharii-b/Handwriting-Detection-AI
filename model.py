import numpy as np


class NeuralNetwork:

    def __init__(self):

        # Hidden layer parameters
        self.W1 = np.random.randn(784, 128) * np.sqrt(2 / 784)
        self.b1 = np.zeros((1, 128))

        # Output layer parameters
        self.W2 = np.random.randn(128, 10) * np.sqrt(2 / 128)
        self.b2 = np.zeros((1, 10))

    def relu(self, x):
        return np.maximum(0, x)

    def softmax(self, x):

        exp_values = np.exp(x - np.max(x, axis=1, keepdims=True))

        return exp_values / np.sum(exp_values, axis=1, keepdims=True)

    def forward(self, X):

        # Hidden layer
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = self.relu(self.Z1)

        # Output layer
        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = self.softmax(self.Z2)

        return self.A2

