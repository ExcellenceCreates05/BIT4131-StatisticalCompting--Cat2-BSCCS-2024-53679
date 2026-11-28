"""Topic 13: Time-series decomposition and forecasting."""

import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tsa.seasonal import seasonal_decompose

from data_setup import create_datasets
from project_utils import RAW_DATA_DIR, save_figure


create_datasets()
df = pd.read_csv(RAW_DATA_DIR / "time_series.csv", parse_dates=["date"])
series = pd.Series(df["sales"].values, index=df["date"])
decomposition = seasonal_decompose(series, model="additive", period=12)

figure = decomposition.plot()
figure.set_size_inches(11, 8)
figure.suptitle("Additive Time-Series Decomposition", y=1.02)
print("Saved:", save_figure("13_time_series_decomposition.png", figure))

forecast = series.iloc[-12:].copy()
forecast.index = pd.date_range(
    series.index[-1] + pd.offsets.MonthEnd(),
    periods=12,
    freq="ME",
)
acf_figure, acf_ax = plt.subplots(figsize=(8, 4))
plot_acf(series, ax=acf_ax, lags=24)
acf_ax.set(title="Autocorrelation Function")
print("Saved:", save_figure("13_time_series_acf.png", acf_figure))

print("\nBasic seasonal-naive forecast:")
print(pd.DataFrame({"forecast": forecast.values},
                   index=forecast.index).head().round(2).to_string())
print("\nInterpretation:")
print("The decomposition separates upward trend, yearly seasonality, and "
      "irregular residual variation. The ACF indicates correlation at seasonal lags.")
