## Importing necessary modules
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Dense
from tensorflow.keras.regularizers import l2
from tensorflow.keras.layers import Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Importing the MNIST dataset

def load_mnist():
    """
    Load the MNIST dataset and return the training and test data.
    """
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    # Normalize image pixel values by dividing by 255 (grayscale)
    gray_scale = 255

    x_train = x_train.astype('float32') / gray_scale
    x_test = x_test.astype('float32') / gray_scale

    return (x_train, y_train), (x_test, y_test)

# # Checking the shape of feature and target matrices
# print("Feature matrix (x_train):", x_train.shape)
# print("Target matrix (y_train):", y_train.shape)
# print("Feature matrix (x_test):", x_test.shape)
# print("Target matrix (y_test):", y_test.shape)

# Visualizing 100 images from the training data
def visualize_images(x_train):
    """
    Visualize the first 100 images from the training data.
    """
    plt.figure(
        figsize=(10, 10),
        dpi=80,
        facecolor='w',
        edgecolor='k'
    )
    plt.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)
    plt.subplot(111)
    plt.axis('off')
    plt.title('First 100 images from the training data')
    plt.imshow(
        x_train[0:100].reshape(10, 10, 28, 28).transpose(0, 2, 1, 3).reshape(10 * 28, 10 * 28),
        cmap=plt.cm.binary,
        interpolation='nearest'
    )
    plt.show()

# Main function
# You can change arguments as you need
def main():
    """
    Main function to load the MNIST dataset and visualize the images,
    and then build and train the MLP model with specific parameters.
    """
    # Load the MNIST dataset
    (x_train, y_train), (x_test, y_test) = load_mnist()
    # Visualize the first 100 images from the training data
    visualize_images(x_train)

    # Add your code here to build the MLP model and train it based on the requirements
    # of the assignment.


# Run the main function (entry point)
if __name__ == "__main__":
    main()