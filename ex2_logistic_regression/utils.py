import numpy as np
import matplotlib.pyplot as plt

def load_data1(filename):
    data = np.loadtxt(filename, delimiter=',')
    """
    The np.loadtxt() function is used to load data from a text file.
     It reads the data and converts it into a NumPy array.
    The 'delimiter' parameter specifies the character used to
     separate values in the file.
    """
    X = data[:,:2]
    y = data[:,2]
    return X, y


def plot_data(X, y, pos_label="y=1", neg_label="y=0"):
    """
    Plots the given data points, distinguishing between positive and negative labels.
    Args:
        :param X: A 2D array of data points.
        :type X: numpy.ndarray
        :param y: A 1D array of labels for the data points in `X`.
        :type y: numpy.ndarray
        :param pos_label: The label for the positive class. Defaults to "y=1".
        :type pos_label: str
        :param neg_label: The label for the negative class. Defaults to "y=0".
        :type neg_label: str
    Returns:
        :returns: None
        :rtype: None
    """
    positive = y == 1
    negative = y == 0
    # Plot examples
    # plt.plot(X[positive, 0], X[positive, 1], 'k+', label=pos_label)
    # # 指定线型为黑色加号样式
    # plt.plot(X[negative, 0], X[negative, 1], 'yo', label=neg_label)
    # # 指定线型为黄色圆圈
    plt.scatter(X[positive, 0], X[positive, 1], marker='x', c='black', label=pos_label)
    # 指定线型为黑色加号样式
    plt.scatter(X[negative, 0], X[negative, 1], marker='o', c='y', label=neg_label)
    # 指定线型为黄色圆圈


def sig(z):
    return 1 / (1 + np.exp(-z))


def map_feature(X1, X2):
    """
    Feature mapping function to polynomial features
    """
    X1 = np.atleast_1d(X1)
    X2 = np.atleast_1d(X2)
    degree = 6
    out = []
    for i in range(1, degree+1):
        for j in range(i + 1):
            out.append((X1**(i-j) * (X2**j)))
    return np.stack(out, axis=1)



def plot_decision_boundary(w, b, X, y):
    # Credit to dibgerge on Github for this plotting code

    plot_data(X[:, 0:2], y)

    if X.shape[1] <= 2:
        plot_x = np.array([min(X[:, 0]), max(X[:, 0])])
        plot_y = (-1. / w[1]) * (w[0] * plot_x + b)

        plt.plot(plot_x, plot_y, c="b")

    else:
        u = np.linspace(-1, 1.5, 50)
        v = np.linspace(-1, 1.5, 50)

        z = np.zeros((len(u), len(v)))

        # Evaluate z = theta*x over the grid
        for i in range(len(u)):
            for j in range(len(v)):
                z[i, j] = sig(np.dot(map_feature(u[i], v[j]), w) + b)

        # important to transpose z before calling contour
        z = z.T

        # Plot z = 0
        plt.contour(u, v, z, levels=[0.5], colors="g")
