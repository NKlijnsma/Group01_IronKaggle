#%%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

#%%
df = pd.read_csv("sales.csv")

df.head(5)

print(df.shape)
print("---------------------")
print(df.dtypes)
print("---------------------")

# 1. Missing values per column
print(df.isna().sum())
print("---------------------")

# 2. How many ROWS have at least one missing value
print(df.isna().any(axis=1).sum())
print("---------------------")

#%%
# state_holiday has the values 0, a, b, c
# pd.to_numeric(..., errors="coerce") turned a, b, c into NaN -> we lost 19,680 holiday rows
print(df["state_holiday"].value_counts())
print("---------------------")

# keep the letters and make one 0/1 column per holiday type instead
df["state_holiday"] = df["state_holiday"].astype(str)
df = pd.get_dummies(df, columns=["state_holiday"], drop_first=True, dtype=int)

#%%
# date is text -> take the parts out as numbers
df["date"] = pd.to_datetime(df["date"])
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day

df.head(5)

#%%
#correlation between features (and the target) to further decision
corr = df.drop(columns=["date", "Unnamed: 0"]).corr(numeric_only=True)

plt.figure(figsize=(12, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation of numeric features")
plt.tight_layout()
plt.show()

#%%
#target
y = df["sales"]

#final features
F = df.drop(columns=["sales", "Unnamed: 0", "date"])

#same features but WITHOUT the number of customers (leakage check)
F_no_customers = F.drop(columns=["nb_customers_on_day"])

print(F.dtypes)
print("---------------------")
print(y.head(3))
print("---------------------")

#%%
# RANDOM split (what we did first)
X_train, X_test, y_train, y_test = train_test_split(
    F, y, test_size=0.2, random_state=42
)

print("Training set size: ", X_train.shape[0])
print("Test set size:     ", X_test.shape[0])

print(X_train.columns.tolist())

#%%
# 1. Create the model
model = LinearRegression()

# 2. Train on the training set
model.fit(X_train, y_train)

print("Model trained!")

coefficients = pd.Series(model.coef_, index=F.columns)
print("Intercept:", round(model.intercept_, 4))
print("\nFeature coefficients:")
print(coefficients.round(4))

y_test_pred = model.predict(X_test)
r2_test = r2_score(y_test, y_test_pred)
print(f"R² (test set): {r2_test:.4f}")

#%%
# compare all the models on the same train/test split
def compare_models(X_train, X_test, y_train, y_test):
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=1.0),
        "Decision Tree": DecisionTreeRegressor(max_depth=12, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(random_state=42),
    }

    rows = []
    for name, m in models.items():
        start = time.time()
        m.fit(X_train, y_train)
        seconds = time.time() - start

        pred_train = m.predict(X_train)
        pred_test = m.predict(X_test)
        rows.append({
            "model": name,
            "train_MAE": mean_absolute_error(y_train, pred_train),
            "test_MAE": mean_absolute_error(y_test, pred_test),
            "train_R2": r2_score(y_train, pred_train),
            "test_R2": r2_score(y_test, pred_test),
            "seconds": seconds,
        })

    # baseline: always guess the average sales
    baseline = [y_train.mean()] * len(y_test)
    rows.append({
        "model": "Baseline (mean)",
        "test_MAE": mean_absolute_error(y_test, baseline),
        "test_R2": r2_score(y_test, baseline),
    })

    results = pd.DataFrame(rows).sort_values("test_MAE").round(3)
    return results

#%%
# Experiment 1: random split, WITH customers
results_1 = compare_models(X_train, X_test, y_train, y_test)
print("Random split - WITH customers")
print(results_1)

#%%
# Experiment 2: random split, WITHOUT customers
# nb_customers_on_day is only known at the END of the day -> can't use it to predict the future
X_train, X_test, y_train, y_test = train_test_split(
    F_no_customers, y, test_size=0.2, random_state=42
)

results_2 = compare_models(X_train, X_test, y_train, y_test)
print("Random split - WITHOUT customers")
print(results_2)

#%%
# Experiment 3: TIME split, WITHOUT customers
# train on the past, test on the future (like in real life)
train_rows = df["date"] < "2015-06-01"
test_rows = df["date"] >= "2015-06-01"

X_train = F_no_customers[train_rows]
X_test = F_no_customers[test_rows]
y_train = y[train_rows]
y_test = y[test_rows]

print("Training set size: ", X_train.shape[0])
print("Test set size:     ", X_test.shape[0])

results_3 = compare_models(X_train, X_test, y_train, y_test)
print("Time split - WITHOUT customers")
print(results_3)

#%%
# Extra: closed stores always sell 0
print(df[df["open"] == 0]["sales"].value_counts())

# train only on open days (same time split as experiment 3)
open_train = X_train["open"] == 1
model = HistGradientBoostingRegressor(random_state=42)
model.fit(X_train[open_train], y_train[open_train])

y_test_pred = model.predict(X_test)
y_test_pred[X_test["open"] == 0] = 0      # closed -> 0 sales

print("Hist Gradient Boosting, open days only + closed = 0")
print("test MAE:", round(mean_absolute_error(y_test, y_test_pred), 3))
print("test R2: ", round(r2_score(y_test, y_test_pred), 3))