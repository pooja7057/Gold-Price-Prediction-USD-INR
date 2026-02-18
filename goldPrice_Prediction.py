

# GOLD PRICE PREDICTION USING SIMPLE LINEAR REGRESSION
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt


# LOAD DATA
df = pd.read_csv(r"C:\Users\HP\Documents\python notes\Machine Learning\Gold vs USDINR.csv")
print("Original Dataset Shape:", df.shape)


# FIX CURRENCY FORMAT ISSUE
df["Goldrate"] = df["Goldrate"].astype(str).str.replace("₹", "", regex=False)
df["Goldrate"] = df["Goldrate"].str.replace(",", "", regex=False)
df["Goldrate"] = pd.to_numeric(df["Goldrate"], errors="coerce")

df["USD_INR"] = df["USD_INR"].astype(str).str.replace(",", "", regex=False)
df["USD_INR"] = pd.to_numeric(df["USD_INR"], errors="coerce")

# Drop any conversion errors
df = df.dropna()

print("Dataset Shape After Numeric Conversion:", df.shape)


# SEGREGATE VARIABLES
X = df[["USD_INR"]]      # Independent Variable
y = df["Goldrate"]       # Dependent Variable

print("\nIndependent Variable: USD_INR")
print("Dependent Variable: Goldrate")


# EDA STATISTICS
print("\n========== EDA STATISTICS ==========")

mean_val = y.mean()
median_val = y.median()
mode_val = y.mode().iloc[0] if not y.mode().empty else "No Mode"
variance_val = y.var()
std_dev_val = y.std()
skewness_val = y.skew()

print("Mean:", mean_val)
print("Median:", median_val)
print("Mode:", mode_val)
print("Variance:", variance_val)
print("Standard Deviation:", std_dev_val)
print("Skewness:", skewness_val)

# Z-Score
z_scores = stats.zscore(y)
print("First 5 Z-Scores:", z_scores[:5])

# T-Score
t_scores = (y - mean_val) / (std_dev_val / np.sqrt(len(y)))
print("First 5 T-Scores:", t_scores[:5].values)


# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# TRAIN MODEL
model = LinearRegression()
model.fit(X_train, y_train)

y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)


# REGRESSION CALCULATIONS
n = len(y_test)
p = 1  # number of predictors

# SSE (Error Sum of Squares)
SSE = np.sum((y_test - y_pred_test) ** 2)

# SST (Total Sum of Squares)
SST = np.sum((y_test - np.mean(y_test)) ** 2)

# SSR (Regression Sum of Squares)
SSR = SST - SSE

# R²
R_square = SSR / SST

# Adjusted R²
adjusted_r2 = 1 - (1 - R_square) * (n - 1) / (n - p - 1)

# Degrees of Freedom
df_regression = p
df_error = n - p - 1
df_total = n - 1


# 8️⃣ COEFFICIENT STATISTICS
residuals = y_test - y_pred_test

# Standard Error of Estimate
SEE = np.sqrt(SSE / df_error)

# Standard Error of Slope
SE_slope = SEE / np.sqrt(np.sum((X_test - np.mean(X_test))**2))
SE_slope = SE_slope.values[0]

slope = model.coef_[0]

# T-statistic
t_stat = slope / SE_slope

# P-value (two-tailed)
p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=df_error))

# 95% Confidence Interval
t_critical = stats.t.ppf(0.975, df=df_error)
margin_error = t_critical * SE_slope

ci_lower = slope - margin_error
ci_upper = slope + margin_error


# F-STATISTIC
MSR = SSR / df_regression
MSE_reg = SSE / df_error
F_stat = MSR / MSE_reg


# MODEL FIT DECISION
r2_train = r2_score(y_train, y_pred_train)
r2_test = r2_score(y_test, y_pred_test)

if abs(r2_train - r2_test) < 0.05:
    model_fit = "Best Fit (Good Generalization)"
elif r2_train > r2_test:
    model_fit = "Overfitting"
else:
    model_fit = "Underfitting"


# PRINT RESULTS
print("\n========== REGRESSION RESULTS ==========")
print("SSE:", SSE)
print("SSR:", SSR)
print("SST:", SST)
print("R²:", R_square)
print("Adjusted R²:", adjusted_r2)

print("\nDegrees of Freedom:")
print("Regression:", df_regression)
print("Error:", df_error)
print("Total:", df_total)

print("\nCoefficient Statistics:")
print("Slope (β1):", slope)
print("T-Statistic:", t_stat)
print("P-Value:", p_value)
print("95% Confidence Interval:", (ci_lower, ci_upper))

print("\nF-Statistic:", F_stat)

print("\nTrain R²:", r2_train)
print("Test R²:", r2_test)
print("Model Diagnosis:", model_fit)

if p_value < 0.05:
    print("Coefficient is statistically significant.")
else:
    print("Coefficient is NOT statistically significant.")


# PLOT
# Sort values for clean regression line
sorted_indices = X_test["USD_INR"].argsort()

X_sorted = X_test.iloc[sorted_indices]
y_pred_sorted = y_pred_test[sorted_indices]

plt.scatter(X_test, y_test, label="Actual")
plt.plot(X_sorted, y_pred_sorted, linewidth=2, label="Prediction")

plt.title("Gold Price Prediction using USD-INR")
plt.xlabel("USD-INR")
plt.ylabel("Goldrate")
plt.legend()
plt.show()
