import pandas as pd
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn

df = pd.read_csv("sales.csv")

df.head(5)

print(df.shape)
print("---------------------")
print(df.dtypes)
print("---------------------")
print(df.value_counts())

# 1. Missing values per column
print(df.isna().sum())
print("---------------------")

# 2. How many ROWS have at least one missing value
print(df.isna().any(axis=1).sum())
print("---------------------")


print(df.shape)
print("---------------------")

# 1. Check: sum of sales when the store is closed
closed = df[df["open"] == 0]
print("Closed rows:", closed.shape[0])
print("Sum of sales when closed:", closed["sales"].sum())
print("---------------------")

# 2. Drop all closed rows (only if the sum above is 0)
df = df[df["open"] == 1]
df = df.reset_index(drop=True)
print("Rows left:", df.shape[0])
print("---------------------")

print(df.shape)


#target
y = df['sales']

#features (initially)
X = df.drop(columns='sales')

#one feature is clearly integer but the numbers are like string
X["state_holiday"] = pd.to_numeric(X["state_holiday"], errors="coerce").astype("Int64")

#print(X["state_holiday"])
X.head(5)

print(X.dtypes)
print("---------------------")


#correlation between features to further decision
#corr = X.drop(columns=['date', 'Unnamed: 0']).corr(numeric_only=True)
corr = df.drop(columns=['Unnamed: 0', 'date', 'open']).corr(numeric_only=True)

plt.figure(figsize=(12, 6))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Correlation of numeric features')
plt.tight_layout()
plt.show()

#final features
F = df.drop(columns=['sales', 'Unnamed: 0', 'date', 'state_holiday'])

#features
print(F.dtypes)
print("---------------------")

#target
print(y.head(3))
print("---------------------")

print(F.value_counts())


#%% Collinearlity = Part II
# Feature vs Target near 0: a candidate (feature itself) to drop, because it's useless

#Target vs Feature 1
plt.scatter(y, df.open, color = 'blue')
plt.xlabel("open")
plt.ylabel("Sales")
plt.show()

#Target vs Feature 2
plt.scatter(y, df.promotion, color = 'blue')
plt.xlabel("promotion")
plt.ylabel("Sales")
plt.show()

#Target vs Feature 3
plt.scatter(y, df.nb_customers_on_day, color = 'blue')
plt.xlabel("number of customer on the day")
plt.ylabel("Sales")
plt.show()

#%% Histograms graphs = Part I
Data_Frame_Histogram = df[['sales', 'open','promotion', 'date', 'nb_customers_on_day']]
Data_Frame_Histogram.hist()
plt.show


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    F, y, test_size=0.2, random_state=42
)

# Note: using a fixed value for "random_state" ensures that every time the code is run, the same observations will be assigned to the training and testing sets. This is useful if you need the same split every time (e.g., when you want to compare different models, for debugging, testing, teaching, etc.)

print("Training set size: ", X_train.shape[0])
print("Test set size:     ", X_test.shape[0])

print(X_train.columns.tolist())   # 'date' should NOT be in the list


from sklearn.linear_model import LinearRegression

# 1. Create the model
model = LinearRegression()

# 2. Train on the training set
model.fit(X_train, y_train)

print("Model trained!")

coefficients = pd.Series(model.coef_, index=F.columns)
print("Intercept:", round(model.intercept_, 4))
print("\nFeature coefficients:")
print(coefficients.round(4))

from sklearn.metrics import r2_score

y_test_pred = model.predict(X_test)

r2_test = r2_score(y_test, y_test_pred)

print(f"R² (test set): {r2_test:.4f}")

from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score

# Step 1: expand features to degree-2 polynomial combinations
poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)   # fit on train, then transform
X_test_poly  = poly.transform(X_test)        # transform test using the same fitted poly

# Step 2: fit linear regression on the expanded features
poly_model = LinearRegression()
poly_model.fit(X_train_poly, y_train)

r2_test_poly  = poly_model.score(X_test_poly, y_test)

print(f"Linear Regression  — R² test: {r2_test:.4f}")
print(f"Polynomial (deg=2) — R² test: {r2_test_poly:.4f}")

import matplotlib.pyplot as plt

degrees = [1, 2, 3]
train_scores = []
test_scores  = []

for degree in degrees:
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    X_tr = poly.fit_transform(X_train)
    X_te = poly.transform(X_test)

    poly_model = LinearRegression()
    poly_model.fit(X_tr, y_train)

    r2_score_train = poly_model.score(X_tr, y_train)
    r2_score_test = poly_model.score(X_te, y_test)
    print(f"\nDegree {degree}...")
    print(f"R2 score on TRAIN set: {r2_score_train}")
    print(f"R2 score on TEST set: {r2_score_test}")

    train_scores.append(r2_score_train)
    test_scores.append(r2_score_test)

import time
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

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

results = pd.DataFrame(rows).sort_values("test_MAE").round(3)
print(results)


#%%
import joblib

# train the chosen model on ALL the training data
final_model = RandomForestRegressor(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
final_model.fit(F, y)

# save it to a file
joblib.dump(final_model, "final_model.joblib")
print("Model saved!")