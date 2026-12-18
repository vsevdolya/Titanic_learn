import seaborn as sns
from Preprocessor import Preprocessor

df = sns.load_dataset("titanic")

# Разделим на train & test

train = df.sample(frac=0.8)
test = df.drop(index=train.index)

preparation = Preprocessor(["age", "fare", "sibsp", "parch"], ["sex", "embarked"], drop_first=True)
print(preparation.fit_transform(train).head())