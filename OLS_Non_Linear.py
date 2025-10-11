import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.api as sm
from statsmodels.sandbox.regression.predstd import wls_prediction_std

np.set_printoptions(precision=3)
np.random.seed(42)

nsample = 50
sig = 0.5
X_base = np.linspace(0, 20, nsample)
X = np.column_stack((X_base, np.sin(X_base), (X_base-5)**2, np.ones(nsample)))
beta = [0.5, 0.5, -0.02, 5.]

y_true = np.dot(X, beta)
y = y_true + sig * np.random.normal(size=nsample)

res = sm.OLS(y, X).fit()
print(res.summary())

prstd, iv_l, iv_u = wls_prediction_std(res)

fig, ax = plt.subplots(figsize=(8, 6))

ax.plot(X_base, y, 'o', label="data")
ax.plot(X_base, y_true, 'b-', label="True")
ax.plot(X_base, res.fittedvalues, 'r--.', label="OLS")
ax.plot(X_base, iv_u, 'r--', label="Prediction Interval")
ax.plot(X_base, iv_l, 'r--')
ax.legend(loc='best')
plt.show()

