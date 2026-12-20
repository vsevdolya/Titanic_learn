import numpy as np
import pandas as pd


class LinearRegression:
    def __init__(self):
        self.coef_ = None
        self.intercept_ = None
        self.n_features_in_ = None

    def fit(self, X, y):
        if X.shape[0] != len(y):
            raise ValueError("Недопустимые размеры данных")
        if len(y.shape) != 1:
            raise ValueError("")
        if len(X.shape) != 2:
            raise ValueError("У матрицы признаков не 2 измерения")

        ones = pd.Series(1.0, index=X.index, name="intercept")
        X_aug = pd.concat([ones, X], axis=1)
        X_arr = np.asarray(X_aug, dtype=float)
        y_arr = np.asarray(y, dtype=float).ravel()

        # solve метод дает на X_test MSE 0.157...
        # beta = np.linalg.solve(X_arr.T @ X_arr, X_arr.T @ y_arr)

        # inverse инверсия матрицы(aka точное решение) дает на Х_test MSE 0.194
        beta = np.linalg.inv(X_arr.T @ X_arr) @ X_arr.T @ y_arr

        self.coef_ = beta[1:]
        self.intercept_ = beta[0]
        self.n_features_in_ = X.shape[1]

        return self

    def predict(self, X):
        if self.coef_ is None:
            raise ValueError("Модель не обучена")
        if len(X.shape) != 2:
            raise ValueError("Данные в LinearRegression имеют неправильный размер")
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Неверное количество признаков")
        y_predict = self.intercept_ + X @ self.coef_

        return y_predict

   """ def mse(self, X, y):
        y_pred = self.predict(X)
        y = np.asarray(y, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        mse = np.mean((y_pred - y)**2)
        return mse

    def r2(self, X, y):
        y_pred = self.predict(X)
        y = np.asarray(y, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)

        return 1 - ss_res / ss_tot"""
