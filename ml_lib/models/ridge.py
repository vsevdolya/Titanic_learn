import numpy as np
class Ridge:
    def __init__(self, alpha=1):
        self.alpha = alpha
        self.coef_ = None
        self.intercept_ = None
        self.n_features_in_ = None

    def fit(self, X, y):
        X_c = X - X.mean(axis=0)
        y_c = y - y.mean()

        self.coef_ = np.linalg.solve(X_c.T @ X_c + self.alpha * np.eye(X_c.shape[1]), X_c.T @ y_c)
        self.intercept_ = y.mean() - X.mean() @ self.coef_
        self.n_features_in_ = X.shape[1]

        return self

    def predict(self, X):
        return X @ self.coef_ + self.intercept_
