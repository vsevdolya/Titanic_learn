import numpy as np


class Lasso:

    def __init__(self, alpha=1, max_iter=1000, tol=1e-6):
        self.alpha = alpha
        self.intercept_ = None
        self.coef_ = None
        self.n_features_in_ = None
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).ravel()

        X_centered = X_arr - X_arr.mean(axis=0)
        y_centered = y_arr - y_arr.mean(axis=0)
        # Координатный спуск

        p = X_arr.shape[1]
        beta = np.zeros(p)
        residual = y_centered.copy()
        col_sq = np.sum(X_centered ** 2, axis=0)

        for iteration in range(self.max_iter):
            max_change = 0.0
            for j in range(p):
                old = beta[j]
                residual = residual + X_centered[:, j] * old

                rho = X_centered[:, j] @ residual
                new = np.sign(rho) * max(abs(rho)-self.alpha/2, 0) / col_sq[j]

                residual = residual - X_centered[:, j] * new
                beta[j] = new
                max_change = max(max_change, abs(new-old))

            if max_change < self.tol:
                break

        self.coef_ = beta
        self.intercept_ = y_arr.mean() - (X_arr.mean(axis=0) @ beta)
        self.n_features_in_ = p

        return self

    def predict(self, X):
        return self.intercept_ + X @ self.coef_
