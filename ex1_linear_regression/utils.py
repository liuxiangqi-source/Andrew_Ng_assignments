import numpy as np


def load_data1():
    data = np.loadtxt('data/ex1data1.txt', delimiter=',')
    X = data[:, 0]
    y = data[:, 1]
    return X, y


def load_data2():
    data = np.loadtxt('data/ex1data2.txt', delimiter=',')
    X = data[:, 0:2]
    y = data[:, 2]
    return X, y