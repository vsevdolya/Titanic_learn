class StandardScaler:
    '''Предобработка данных'''

    def __init__(self):
        self.columns_ = {}

    def fit(self, data):

        '''обучает обработку данных
        :arg
        self fitted :returns
        '''
        self.columns_ = {}
        for column in data.columns:
            if data[column].isna().sum()>0:
                raise ValueError("Некорректные входные данные")
            self.columns_[column] = {"mean": data[column].mean(), "std": data[column].std(ddof=0)}
        return self

    def transform(self, data):
        if len(self.columns_) == 0:
            raise ValueError("scaler не обучен")
        if list(self.columns_.keys()) != list(data.columns):
            raise ValueError("колонки не совпадают")
        result = data.copy()
        for column in self.columns_:
            if data[column].isna().sum()>0:
                raise ValueError("Некорректные входные данные")
            mean_ = self.columns_[column]["mean"]
            std_ = self.columns_[column]["std"]
            if self.columns_[column]["std"] == 0:
                result[column] = result[column] - mean_
            else:
                result[column] = (result[column] - mean_)/std_
        return result

    def fit_transform(self, data):
        return self.fit(data).transform(data)
