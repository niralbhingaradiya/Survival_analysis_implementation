import pandas as pd
import numpy as np
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.datasets import load_rossi
import matplotlib.pyplot as plt
 
# 1. Use a sample dataset from lifelines (can simulate or replace with real medical data)
df = load_rossi()
 
# Columns:
#  - week: duration until event or censoring
#  - arrest: 1 = event occurred (re-arrest), 0 = censored
#  - age, fin (financial aid), etc.
 
# 2. Kaplan-Meier Estimator (univariate survival curve)
kmf = KaplanMeierFitter()
kmf.fit(durations=df["week"], event_observed=df["arrest"])
 
# Plot survival curve
kmf.plot_survival_function()
plt.title("Kaplan-Meier Survival Curve")
plt.xlabel("Weeks")
plt.ylabel("Survival Probability")
plt.show()
 
# 3. Cox Proportional Hazards Model (multivariate regression)
cph = CoxPHFitter()
cph.fit(df, duration_col="week", event_col="arrest")
print("\nCox Model Summary:\n")
cph.print_summary()