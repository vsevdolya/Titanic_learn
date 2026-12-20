from .imputer import Imputer
from .standard_scaler import StandardScaler
from .one_hot_encoder import OneHotEncoder
import pandas as pd
import numpy as np


class Preprocessor:
    def __init__(self, numeric_features, categorical_features, drop_first=True, handle_unknown="error"):
        self.numeric_features = numeric_features.copy()
        self.categorical_features = categorical_features.copy()
        self.output_columns_ = []

        self.numeric_imputer_ = Imputer()
        self.categorical_imputer_ = Imputer()
        self.scaler_ = StandardScaler()
        self.encoder_ = OneHotEncoder(drop_first=drop_first, handle_unknown=handle_unknown)

    def fit(self, data):
        if len(self.numeric_features)== 0 or len(self.categorical_features) == 0:
            raise ValueError("Пустые данные")
        missing = [feature for feature in self.numeric_features+self.categorical_features if feature not in data.columns]
        if missing:
            raise ValueError("Таких признаков нет в данных")
        if set(self.numeric_features) & set(self.categorical_features):
            raise ValueError("Пересекаются списки признаков")
        if len(set(self.numeric_features)) != len(self.numeric_features):
            raise ValueError("Повтор в списке числовых признаков")
        if len(set(self.categorical_features)) != len(self.categorical_features):
            raise ValueError("Повтор в списке категориальных признаков")

        numeric_data = data[self.numeric_features]
        categorical_data = data[self.categorical_features]

        self.numeric_imputer_.fit(numeric_data)
        self.categorical_imputer_.fit(categorical_data)
        numeric_imputed = self.numeric_imputer_.transform(numeric_data)
        categorical_imputed = self.categorical_imputer_.transform(categorical_data)

        self.scaler_.fit(numeric_imputed)
        self.encoder_.fit(categorical_imputed)

        self.output_columns_ = list(self.numeric_features) + self.encoder_.output_columns_

        return self

    def transform(self, data):
        if len(self.output_columns_) == 0:
            raise ValueError("Препроцессор не обучен")
        required = self.numeric_features+self.categorical_features
        missing = [feature for feature in required if feature not in data.columns]
        if missing:
            raise ValueError(f"Не хватает колонок {missing}")


        numeric_data = data[self.numeric_features]
        categorical_data = data[self.categorical_features]

        numeric_data_imputed = self.numeric_imputer_.transform(numeric_data)
        numeric_data_scaled = self.scaler_.transform(numeric_data_imputed)

        categorical_data_imputed = self.categorical_imputer_.transform(categorical_data)
        categorical_data_encoded = self.encoder_.transform(categorical_data_imputed)

        result = pd.concat([numeric_data_scaled, categorical_data_encoded], axis=1)
        result = result[self.output_columns_]
        return result

    def fit_transform(self, data):
        return self.fit(data).transform(data)



