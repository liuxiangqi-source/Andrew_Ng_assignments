import numpy as np

def load_data():
    """
    Loads and returns a subset of data from .npy files.

    :returns: A tuple containing the first 1000 entries of features (X) and labels (y).
    :rtype: Tuple[ndarray, ndarray]
    """
    X = np.load("data/X.npy")
    y = np.load("data/y.npy")
    X = X[0:1000]
    y = y[0:1000]
    return X, y

def load_weights():
    w1 = np.load("data/w1.npy")
    b1 = np.load("data/b1.npy")
    w2 = np.load("data/w2.npy")
    b2 = np.load("data/b2.npy")
    return w1, b1, w2, b2

def sigmoid(x):
    return 1. / (1. + np.exp(-x))
