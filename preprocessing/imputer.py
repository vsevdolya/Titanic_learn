from pandas.api.types import is_numeric_dtype, is_bool_dtype
class Imputer:
    def __init__(self):
        self.columns_ = {}

    def fit(self, data):
        to_pass = {}
        for column in data.columns:
            if data[column].isna().all():
                raise ValueError(f"{column} Пустая колонка")
            if not is_numeric_dtype(data[column].dtype) or is_bool_dtype(data[column].dtype):
                to_pass[column] = ("most_frequent", data[column].mode()[0])
            else:
                to_pass[column] = ("median", data[column].median())
        self.columns_ = to_pass
        return self

    def transform(self, data):
        if len(self.columns_) == 0:
            raise ValueError("не обучена модель")
        if list(data.columns) != list(self.columns_.keys()):
            raise ValueError("Колонки обучения не совпадают с колонками данных, данных трансформу")
        result = data.copy()
        for column in result:
            value = self.columns_[column][1]
            result[column] = result[column].fillna(value)
        return result

    def fit_transform(self, data):
        return self.fit(data).transform(data)