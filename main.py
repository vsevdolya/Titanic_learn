import pandas as pd
import seaborn as sns

from preprocessing import Preprocessor
from models import LinearRegression, Ridge
from metrics import mse, r2

df = sns.load_dataset("titanic")

SEED = 1

train = df.sample(frac=0.8, random_state=SEED)
X_train = train.drop(columns="survived")
y_train = train["survived"]

test = df.drop(index=train.index)
X_test = test.drop(columns="survived")
y_test = test["survived"]

preparation = Preprocessor(["age", "fare", "sibsp", "parch"], ["sex", "embarked"], drop_first=True)

X_train_prepared = preparation.fit_transform(X_train)
X_test_prepared = preparation.transform(X_test)

model = LinearRegression()
ridge = Ridge()

model.fit(X_train_prepared, y_train)
ridge.fit(X_train_prepared, y_train)

print(model.mse(X_test_prepared, y_test))
print(model.r2(X_test_prepared, y_test))
print(mse(ridge.predict(X_test_prepared), y_test))
print(r2(ridge.predict(X_test_prepared), y_test))
