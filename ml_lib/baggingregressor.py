import numpy as np


class BaggingRegressor:
    def __init__(self, base_factory, bootstraps=10, random_state=None):
        self.base_factory = base_factory
        self.bootstraps = bootstraps
        self.random_state = random_state
        self.estimators_ = None

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        n = X.shape[0]
        estimators_ = []
        for _ in range(self.bootstraps):
            indices = rng.integers(0, n, size=n)
            estimator = self.base_factory()
            estimator.fit(X.iloc[indices], y.iloc[indices])
            estimators_.append(estimator)
        self.estimators_ = estimators_

        return self

    def predict(self, X):
        predictions = np.vstack([model.predict(X) for model in self.estimators_])
        return np.mean(predictions, axis=0)


