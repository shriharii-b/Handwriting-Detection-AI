# Handwriting Detection AI

A small machine learning project where I'm building a handwritten digit recognition model from scratch using Python and NumPy.

The idea behind this project is to understand how neural networks actually work instead of directly using a pre-trained model or relying completely on machine learning libraries.

I'm using the MNIST dataset, which contains handwritten digits from 0 to 9.

## What I've Built So Far

I've implemented a basic neural network with:

- 784 input neurons (28 × 28 pixel images)
- 128 neurons in the hidden layer
- 10 output neurons (digits 0–9)

The network uses ReLU in the hidden layer and Softmax in the output layer.

I also implemented the training process myself, including forward propagation, cross-entropy loss, backpropagation and gradient descent.

## Current Results

After training the model for 5 epochs, these were the results:

| Epoch | Loss | Accuracy |
|---|---:|---:|
| 1 | 0.4693 | 92.78% |
| 2 | 0.2579 | 94.10% |
| 3 | 0.2094 | 95.46% |
| 4 | 0.1765 | 96.30% |
| 5 | 0.1537 | 96.66% |

**Test Accuracy: 95.77%**

These are the results from my first working version of the model. I'll experiment with the architecture and training settings as I continue.

## Technologies

- Python
- NumPy
- Matplotlib
- MNIST Dataset

## Project Files

```text
Handwriting-Detection-AI/
│
├── model.py          # Neural network architecture
├── train.py          # Training the model
├── explore_data.py   # Exploring and visualizing MNIST
├── mnist.npz         # Dataset (downloaded locally)
└── trained_model.npz # Saved model weights (generated after training)
```

The dataset and trained model are generated locally and aren't included in the repository.

## Running the Project

Clone the repository:

```bash
git clone https://github.com/shriharii-b/Handwriting-Detection-AI.git
cd Handwriting-Detection-AI
```

Install the required libraries:

```bash
pip install numpy matplotlib
```

Run the dataset exploration:

```bash
python explore_data.py
```

Train the model:

```bash
python train.py
```

The trained weights are saved in `trained_model.npz`. If the file already exists, the training script loads the previous weights instead of starting with random weights.

## What's Next?

This project is still in progress. Some things I want to work on next:

- Create a separate program to predict digits from images.
- Build a small application where I can draw digits and get predictions.
- Experiment with different hidden layer sizes.
- Try building a CNN using TensorFlow.
- Compare both models and understand the difference in their performance.

## Why I'm Building This

I'm using this project to get a better understanding of neural networks by implementing the important parts myself.

I started with individual concepts like neurons, weights and biases, and gradually put them together into a working model.

There is still a lot left to explore, and I'll keep updating this repository as I make progress.
```

**My suggestion:** Keep the README honest and update it as you build new features. Natural project documentation comes from describing what you actually did, what worked, and what you're planning to improve—not from trying to beat AI detectors, which aren't reliable.