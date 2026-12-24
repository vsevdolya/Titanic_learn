

class Pipeline:
    def __init__(self, steps):
        if len(steps) != 2:
            raise ValueError("Неверные аргументы для Pipeline")
        self.steps = steps
        self.preprocessor = steps[0]
        self.model = steps[1]

    def fit(self, X, y):
        X_processed = self.preprocessor.fit_transform(X)
        self.model.fit(X_processed, y)
        return self

    def predict(self, X):
        X_processed = self.preprocessor.transform(X)
        return self.model.predict(X_processed)
