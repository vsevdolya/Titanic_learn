import pandas as pd
import seaborn as sns

from preprocessing import Preprocessor
from models import LinearRegression, Ridge
from metrics import mse, r2
from models import Lasso
df = sns.load_dataset("titanic")

SEED = 1

train = df.sample(frac=0.8, random_state=SEED)
X_train = train.drop(columns="survived")
y_train = train["survived"]

print(X_train.shape)

test = df.drop(index=train.index)
X_test = test.drop(columns="survived")
y_test = test["survived"]

preparation = Preprocessor(["age", "fare", "sibsp", "parch"], ["sex", "embarked"], drop_first=True)

X_train_prepared = preparation.fit_transform(X_train)
X_test_prepared = preparation.transform(X_test)

model = LinearRegression()
ridge = Ridge()
lasso1 = Lasso()
lasso10 = Lasso(alpha=10)
lasso100 = Lasso(alpha=100)

model.fit(X_train_prepared, y_train)
ridge.fit(X_train_prepared, y_train)
lasso1.fit(X_train_prepared, y_train)
lasso10.fit(X_train_prepared, y_train)
lasso100.fit(X_train_prepared, y_train)

print(lasso1.coef_)
print(lasso10.coef_)
print(lasso100.coef_)





