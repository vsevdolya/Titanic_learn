import numpy as np


def mse(y_true, y_pred):

    return np.mean((y_true-y_pred)**2)


def rmse(y_true, y_pred):
    return np.sqrt(mse(y_true, y_pred))


def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot


def mae(y_true, y_pred):
    return np.mean(np.abs((y_true-y_pred)))
