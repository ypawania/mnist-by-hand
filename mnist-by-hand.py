import argparse
from pathlib import Path

import numpy as np

''' move forward across a single layer
 activations are column vector 
 weights are [output x input] vector'''


def feedforward(weights, x, b):
    a = x
    activations = [x]
    for i in range(len(weights) - 1):
        z = weights[i] @ a + b[i] 
        a = np.maximum(z, 0)
        activations.append(a)

    z = weights[-1] @ a + b[-1]
    return activations, z


def softmax(z):
    shifted = z - np.max(z)
    return np.divide(np.exp(shifted), np.sum(np.exp(shifted)))

def cross_entropy(probabilities, label):
    return (-1 * np.log(probabilities[label][0]))

def forward_pass(weights, inputs, b, label):
    final_activations, z = feedforward(weights, inputs, b) 
    probs = softmax(z)
    # Compute the same loss from logits to avoid taking log(0) after underflow.
    shifted = z - np.max(z)
    loss = np.log(np.sum(np.exp(shifted))) - shifted[label, 0]
    final_activations.append(probs)
    return final_activations, loss


def backprop(weights, activations, label):

    # output layer
    # del c / del z = p - xonehot for cross entropy with softmax
    dz = activations[-1].copy()
    dz[label] -= 1
    dw = dz @ activations[-2].T
    da = weights[-1].T @ dz

    grad_weights = [dw]
    grad_biases = [dz]   

    # every previous layer from the second last
    for i in range(len(weights) - 2, -1, -1):
        dz = da * (activations[i + 1] > 0) # del a / del z successive layer's activations hadamard derivative of relu
        dw = dz @ activations[i].T  # del z / del w = del_layer @ prev activations.transposed
        grad_weights.append(dw)     
        grad_biases.append(dz)
        da = weights[i].T @ dz     # del_layer now equals del_layer @ current layer's weights transposed

    # reverse biases and weights to put in same order as network
    grad_biases.reverse()      
    grad_weights.reverse()

    return grad_weights, grad_biases

def train_step(weights, biases, x, label, learning_rate):
    """Update floating-point parameters in place and return the pre-update loss."""
    activations, loss = forward_pass(weights, x, biases, label)
    grad_weights, grad_biases = backprop(weights, activations, label)

    for i in range(len(weights)):
        weights[i] -= learning_rate * grad_weights[i]
        biases[i] -= learning_rate * grad_biases[i]

    return loss



''' boilerplate not written by hand'''

def initialize_network(rng):
    layer_sizes = (784, 128, 64, 32, 16, 10)
    weights = []
    biases = []
    for input_size, output_size in zip(layer_sizes[:-1], layer_sizes[1:]):
        scale = np.sqrt(2 / input_size)
        weights.append(rng.normal(0, scale, (output_size, input_size)))
        biases.append(np.zeros((output_size, 1)))
    return weights, biases


def load_mnist(path, validation_size, rng):
    with np.load(path) as data:
        train_images = data["x_train"].reshape(-1, 784, 1).astype(np.float32) / 255
        train_labels = data["y_train"]
        test_images = data["x_test"].reshape(-1, 784, 1).astype(np.float32) / 255
        test_labels = data["y_test"]

    if not 0 < validation_size < len(train_images):
        raise ValueError(f"Validation size must be between 1 and {len(train_images) - 1}.")
    indices = rng.permutation(len(train_images))
    validation_indices = indices[:validation_size]
    train_indices = indices[validation_size:]
    return (
        (train_images[train_indices], train_labels[train_indices]),
        (train_images[validation_indices], train_labels[validation_indices]),
        (test_images, test_labels),
    )


def train_batch(weights, biases, images, labels, learning_rate):
    weight_sums = [np.zeros_like(weight) for weight in weights]
    bias_sums = [np.zeros_like(bias) for bias in biases]
    total_loss = 0.0

    for image, label in zip(images, labels):
        activations, loss = forward_pass(weights, image, biases, label)
        grad_weights, grad_biases = backprop(weights, activations, label)
        total_loss += loss
        for i in range(len(weights)):
            weight_sums[i] += grad_weights[i]
            bias_sums[i] += grad_biases[i]

    step_size = learning_rate / len(images)
    for i in range(len(weights)):
        weights[i] -= step_size * weight_sums[i]
        biases[i] -= step_size * bias_sums[i]
    return total_loss


def evaluate(weights, biases, images, labels):
    total_loss = 0.0
    correct = 0
    for image, label in zip(images, labels):
        activations, loss = forward_pass(weights, image, biases, label)
        total_loss += loss
        correct += int(np.argmax(activations[-1]) == label)
    return total_loss / len(images), correct / len(images)


def main():
    parser = argparse.ArgumentParser(description="Train a NumPy MLP on MNIST.")
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("mnist.npz"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--validation-size", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1 or args.epochs < 1:
        parser.error("Batch size and epochs must be positive.")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be finite and positive.")
    if args.seed < 0:
        parser.error("Seed must be nonnegative.")

    rng = np.random.default_rng(args.seed)
    try:
        (images, labels), validation, test = load_mnist(args.data, args.validation_size, rng)
    except (OSError, KeyError, ValueError) as error:
        parser.error(f"Could not load MNIST from {args.data}: {error}")

    weights, biases = initialize_network(rng)
    print(f"MNIST split: {len(images)} train, {len(validation[0])} validation, "
          f"{len(test[0])} test", flush=True)
    for epoch in range(1, args.epochs + 1):
        indices = rng.permutation(len(images))
        total_loss = 0.0
        for start in range(0, len(images), args.batch_size):
            batch = indices[start:start + args.batch_size]
            total_loss += train_batch(weights, biases, images[batch], labels[batch],
                                      args.learning_rate)
        val_loss, val_accuracy = evaluate(weights, biases, *validation)
        print(f"Epoch {epoch}: train loss {total_loss / len(images):.4f}, "
              f"validation loss {val_loss:.4f}, validation accuracy {val_accuracy:.2%}",
              flush=True)

    test_loss, test_accuracy = evaluate(weights, biases, *test)
    print(f"Test loss {test_loss:.4f}, test accuracy {test_accuracy:.2%}")


if __name__ == "__main__":
    main()
