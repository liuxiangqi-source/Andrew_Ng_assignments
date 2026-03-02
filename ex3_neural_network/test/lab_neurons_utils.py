import numpy as np
import matplotlib.pyplot as plt

plt.style.use('./deeplearning.mplstyle')
from matplotlib import cm
import matplotlib.colors as colors
from lab_utils_common import dlc


def plt_prob_1d(ax, fwb):
    """ plots a decision boundary but include shading to indicate the probability """
    #setup useful ranges and common linspaces
    x_space = np.linspace(0, 5, 50)
    y_space = np.linspace(0, 1, 50)

    # get probability for x range, extend to y
    z = np.zeros((len(x_space), len(y_space)))
    for i in range(len(x_space)):
        x = np.array([[x_space[i]]])
        z[:, i] = fwb(x)

    cmap = plt.get_cmap('Blues')
    new_cmap = truncate_colormap(cmap, 0.0, 0.5)
    pcm = ax.pcolormesh(x_space, y_space, z,
                        norm=cm.colors.Normalize(vmin=0, vmax=1),
                        cmap=new_cmap, shading='nearest', alpha=0.9)
    ax.figure.colorbar(pcm, ax=ax)


def truncate_colormap(cmap, minval=0.0, maxval=1.0, n=100):
    """ truncates color map """
    new_cmap = colors.LinearSegmentedColormap.from_list(
        'trunc({n},{a:.2f},{b:.2f})'.format(n=cmap.name, a=minval, b=maxval),
        cmap(np.linspace(minval, maxval, n)))
    return new_cmap


def sigmoidnp(z):
    """
    Compute the sigmoid of z
    Parameters
    ----------
    z : array_like
        A scalar or numpy array of any size.
    Returns
    -------
     g : array_like
         sigmoid(z)
    """
    z = np.clip(z, -500, 500)  # protect against overflow
    g = 1.0 / (1.0 + np.exp(-z))
    return g


def plt_linear(X_train, Y_train, prediction_tf, prediction_np):
    """
    Plots the linear regression predictions using both TensorFlow and Numpy outputs
    against the training data. The function generates a figure with two subplots,
    each showing the scatter plot of the training data points and the corresponding
    linear model output for comparison.

    :param X_train: Training data input, typically representing the size of houses.
    :type X_train: numpy.ndarray or list
    :param Y_train: Training data output, typically representing the price of houses.
    :type Y_train: numpy.ndarray or list
    :param prediction_tf: Predicted values from a TensorFlow model.
    :type prediction_tf: numpy.ndarray or list
    :param prediction_np: Predicted values from a Numpy-based calculation.
    :type prediction_np: numpy.ndarray or list

    :returns: This function does not return any value. It is used for visualization purposes only.
    :rtype: None
    """
    fig, ax = plt.subplots(1, 2, figsize=(16, 4))
    # figsize参数：(width, height)，单位英寸(~2.54cm)
    ax[0].scatter(X_train, Y_train, marker='x', c='r', label="Data Points")
    ax[0].plot(X_train, prediction_tf, c=dlc['dlblue'], label="model output")
    ax[0].text(1.6, 350, r"y=$200 x + 100$", fontsize='xx-large', color=dlc['dlmagenta'])
    ax[0].legend(fontsize='xx-large')
    ax[0].set_ylabel('Price (in 1000s of dollars)', fontsize='xx-large')
    ax[0].set_xlabel('Size (1000 sqft)', fontsize='xx-large')
    ax[0].set_title("Tensorflow prediction", fontsize='xx-large')

    ax[1].scatter(X_train, Y_train, marker='x', c='r', label="Data Points")
    ax[1].plot(X_train, prediction_np, c=dlc['dlblue'], label="model output")
    ax[1].text(1.6, 350, r"y=$200 x + 100$", fontsize='xx-large', color=dlc['dlmagenta'])
    ax[1].legend(fontsize='xx-large')
    ax[1].set_ylabel('Price (in 1000s of dollars)', fontsize='xx-large')
    ax[1].set_xlabel('Size (1000 sqft)', fontsize='xx-large')
    ax[1].set_title("Numpy prediction", fontsize='xx-large')
    plt.show()


def plt_logistic(X_train, Y_train, model, set_w, set_b, pos, neg):
    """
    Plots the logistic regression model predictions for both a TensorFlow and a Numpy implementation.
    The function generates two subplots: one for the TensorFlow model's predictions and another for the Numpy
    model's predictions, allowing for a visual comparison of the two. The training data is also plotted on
    both subplots to illustrate how well the models fit the data.

    :param X_train: Training data features.
    :type X_train: numpy.ndarray
    :param Y_train: Training data labels.
    :type Y_train: numpy.ndarray
    :param model: A TensorFlow model that has been trained on the data.
    :type model: tensorflow.keras.Model
    :param set_w: Weight parameter for the Numpy model.
    :type set_w: float
    :param set_b: Bias parameter for the Numpy model.
    :type set_b: float
    :param pos: Indices of positive class instances in the training data.
    :type pos: list or numpy.ndarray
    :param neg: Indices of negative class instances in the training data.
    :type neg: list or numpy.ndarray
    """
    fig, ax = plt.subplots(1, 2, figsize=(16, 4))

    layerf = lambda x: model.predict(x)
    plt_prob_1d(ax[0], layerf)

    ax[0].scatter(X_train[pos], Y_train[pos], marker='x', s=80, c='red', label="y=1")
    ax[0].scatter(X_train[neg], Y_train[neg], marker='o', s=100, label="y=0", facecolors='none',
                  edgecolors=dlc["dlblue"], lw=3)

    ax[0].set_ylim(-0.08, 1.1)
    ax[0].set_xlim(-0.5, 5.5)
    ax[0].set_ylabel('y', fontsize=16)
    ax[0].set_xlabel('x', fontsize=16)
    ax[0].set_title('Tensorflow Model', fontsize=20)
    ax[0].legend(fontsize=16)

    layerf = lambda x: sigmoidnp(np.dot(set_w, x.reshape(1, 1)) + set_b)
    plt_prob_1d(ax[1], layerf)

    ax[1].scatter(X_train[pos], Y_train[pos], marker='x', s=80, c='red', label="y=1")
    ax[1].scatter(X_train[neg], Y_train[neg], marker='o', s=100, label="y=0", facecolors='none',
                  edgecolors=dlc["dlblue"], lw=3)

    ax[1].set_ylim(-0.08, 1.1)
    ax[1].set_xlim(-0.5, 5.5)
    ax[1].set_ylabel('y', fontsize=16)
    ax[1].set_xlabel('x', fontsize=16)
    ax[1].set_title('Numpy Model', fontsize=20)
    ax[1].legend(fontsize=16)
    plt.show()
