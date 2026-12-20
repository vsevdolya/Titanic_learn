import numpy as np


def mse(y_pred, y_true):
    return np.mean((y_true-y_pred)**2)


def r2(y_pred, y_true):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot
