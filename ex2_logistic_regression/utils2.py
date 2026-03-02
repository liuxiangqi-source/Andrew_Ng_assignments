import numpy as np
import matplotlib.pyplot as plt


def load_data(filename):
    data = np.loadtxt(filename, delimiter=',', dtype=np.float32)
    X = data[:, 0:2]
    y = data[:, 2]
    return X, y


def plot_scatter(X, y, ax, x_label='y=1', y_label='y=0'):
    pos = (y == 1)
    neg = (y == 0)
    # plot the positive variables:
    ax.scatter(X[pos, 0], X[pos, 1], marker='+', c='k', label=x_label)
    ax.scatter(X[neg, 0], X[neg, 1], marker='o', c='y', label=y_label)
