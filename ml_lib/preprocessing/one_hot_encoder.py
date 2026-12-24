import pandas as pd

class OneHotEncoder:

    def __init__(self, drop_first=False, handle_unknown="error"):
        if handle_unknown not in {"error", "ignore"}:
            raise ValueError("handle_unknown неверный")
        self.categories_ = {}
        self.drop_first = drop_first
        self.output_columns_ = []
        self.active_categories_ = {}
        self.handle_unknown = handle_unknown

    def fit(self, data):
        to_pass_categories_ = {}
        to_pass_output_columns_ = []
        to_pass_active_categories_ = {}

        for column in data.columns:
            if data[column].isna().any():
                raise ValueError("Неправильный порядок сборки: Имеются пустые ячейки в данных")

            to_pass_categories_[column] = sorted(data[column].unique())

            if self.drop_first:
                active = to_pass_categories_[column][1:]
            else:
                active = to_pass_categories_[column]

            to_pass_output_columns_.extend(f"{column}_{value}" for value in active)
            to_pass_active_categories_[column] = active

        self.categories_ = to_pass_categories_
        self.active_categories_ = to_pass_active_categories_
        self.output_columns_ = to_pass_output_columns_
        return self

    def transform(self, data):
        if self.categories_ == {}:
            raise ValueError("fit не обучен")
        if list(self.categories_.keys()) != list(data.columns):
            raise ValueError("несостыковка по колонкам")
        if data.isna().any().any():
            raise ValueError("пропуски в данных поданных в OneHotEncoder")


        result = pd.DataFrame(index=data.index)
        for feature, categories in self.active_categories_.items():
            unknown = ~data[feature].isin(self.categories_[feature])
            if unknown.any() and self.handle_unknown == "error":
                raise ValueError("В данных для трансфора есть новые значения категориальных признаков")
            for category in categories:
                column_name = f"{feature}_{category}"
                result[column_name] = (data[feature] == category).astype(int)

        result = result[self.output_columns_]
        return result

    def fit_transform(self, data):
        return self.fit(data).transform(data)



