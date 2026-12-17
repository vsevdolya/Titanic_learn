import seaborn as sns


df = sns.load_dataset("titanic")

# Разделим на train & test

train = df.sample(frac=0.8)
test = df.drop(index=train.index)

# Теперь рассмотрим train данные

print(train.shape)
print(train.value_counts())
print(train.isna().sum())

# Для начала возьмем следующие числовые признаки: "age", "fare", "sibsp", "parch"
# Категориальные: "sex", "embarked"


"""df.dropna(subset=["embarked"], inplace=True)
df.dropna(subset=["embark_town"], inplace=True)
df.drop(columns=["deck", "alive", "pclass"], inplace=True)
median_age = df["age"].median()
df["age"].fillna(median_age, inplace=True)
print(df.shape)"""
