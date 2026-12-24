import numpy as np


class KFold:
    def __init__(self, n_splits=5, shuffle=True, random_state=None):
        if not (isinstance(n_splits, int) and n_splits >= 2):
            raise ValueError("Количество фолдов должно быть натуральным числом, большим 1")

        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, X, y=None):
        length = X.shape[0]
        if length < self.n_splits:
            raise ValueError("Слишком много сплитов")
        indices = np.arange(length)

        if self.shuffle:
            rng = np.random.default_rng(self.random_state)
            indices = rng.permutation(indices)
        indices_split = np.array_split(indices, self.n_splits)
        for index, validation in enumerate(indices_split):
            train = np.concatenate([fold for x, fold in enumerate(indices_split) if x != index])
            yield train, validation


class StratifiedKFold(KFold):
    def split(self, X, y=None):
        if y is None:
            raise ValueError("Для StratifiedKFold необходимо передать y")
        if X.shape[0] < self.n_splits:
            raise ValueError("Слишком много сплитов")
        y_arr = np.asarray(y)
        if len(y_arr) != X.shape[0]:
            raise ValueError("Данные разных размеров")

        n_splits = self.n_splits
        folds = [[] for _ in range(n_splits)]
        rng = np.random.default_rng(self.random_state)
        for cls in np.unique(y_arr):
            idx = np.flatnonzero(y_arr == cls)
            if len(idx) < n_splits:
                raise ValueError(f"В классе {cls} не хватает представителей для данного сплита")
            if self.shuffle:
                idx = rng.permutation(idx)
            for fold_number, part in enumerate(np.array_split(idx, n_splits)):
                folds[fold_number].append(part)
        for i in range(n_splits):
            validation = np.concatenate(folds[i])
            train = np.concatenate([np.concatenate(x) for j, x in enumerate(folds) if j != i])
            yield train, validation


def cross_validate(pipeline_maker, X, y, cv, scoring):
    scores = []

    for train_idx, valid_idx in cv.split(X, y):
        pipeline = pipeline_maker()
        pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
        pred = pipeline.predict(X.iloc[valid_idx])
        scores.append(scoring(y.iloc[valid_idx], pred))

    return np.array(scores)
