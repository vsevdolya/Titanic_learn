import pandas as pd
import numpy as np
import seaborn as sns

from preprocessing import Preprocessor
from models import LinearRegression, Ridge, Lasso
from metrics import mse, r2
from pipeline import Pipeline

df = sns.load_dataset("titanic")

SEED = 1

train = df.sample(frac=0.8, random_state=SEED)
X_train = train.drop(columns="survived")
y_train = train["survived"]

test = df.drop(index=train.index)
X_test = test.drop(columns="survived")
y_test = test["survived"]

model = LinearRegression()
ridge = Ridge()
lasso = Lasso()

preprocessor_model = Preprocessor(["age", "fare", "sibsp", "parch"], ["sex", "embarked"], drop_first=True)
preprocessor_ridge = Preprocessor(["age", "fare", "sibsp", "parch"], ["sex", "embarked"], drop_first=True)
preprocessor_lasso = Preprocessor(["age", "fare", "sibsp", "parch"], ["sex", "embarked"], drop_first=True)

pipeline_model = Pipeline([preprocessor_model, model])
pipeline_ridge = Pipeline([preprocessor_ridge, ridge])
pipeline_lasso = Pipeline([preprocessor_lasso, lasso])

pipeline_model.fit(X_train, y_train)
pipeline_ridge.fit(X_train, y_train)
pipeline_lasso.fit(X_train, y_train)

y_predict_model = pipeline_model.predict(X_test)
y_predict_ridge = pipeline_ridge.predict(X_test)
y_predict_lasso = pipeline_lasso.predict(X_test)

print(f"for model: MSE = {mse(y_test, y_predict_model)}, R2 = {r2(y_test, y_predict_model)}")
print(f"for ridge: MSE = {mse(y_test, y_predict_ridge)}, R2 = {r2(y_test, y_predict_ridge)}")
print(f"for lasso: MSE = {mse(y_test, y_predict_lasso)}, R2 = {r2(y_test, y_predict_lasso)}")

