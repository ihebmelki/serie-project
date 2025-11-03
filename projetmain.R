############################################################
# Mini-Project: Gold & Oil Time Series Forecasting
# Author: [Your Name]
# Date: [Insert Date]
############################################################

# 1️⃣ Load required libraries
# Only once at the top
library(quantmod)   # For downloading financial data
library(zoo)        # For missing value imputation
library(forecast)   # For time series analysis
library(tseries)    # For additional TS functions
library(ggplot2)    # For visualization
library(xts)        # For time series objects

# 2️⃣ Import data from Yahoo Finance
getSymbols("GC=F", from = "2018-01-01", src = "yahoo")  # Gold
getSymbols("CL=F", from = "2018-01-01", src = "yahoo")  # Oil

# Check first rows (optional)
head(`GC=F`)
head(`CL=F`)

# 3️⃣ Check and handle missing values
sum(is.na(`GC=F`))  # Gold missing values
sum(is.na(`CL=F`))  # Oil missing values


# Forward fill missing values (recommended for financial series)
GC_clean <- na.locf(`GC=F`)
CL_clean <- na.locf(`CL=F`)

# Confirm no more missing values
sum(is.na(GC_clean))  # should be 0
sum(is.na(CL_clean))  # should be 0

# 4️⃣ Extract closing prices and create time series objects
gold_prices <- GC_clean$`GC=F.Close`
oil_prices  <- CL_clean$`CL=F.Close`

# Daily trading days ~252 per year
gold_ts <- ts(gold_prices, start = c(2018, 1), frequency = 252)
oil_ts  <- ts(oil_prices, start = c(2018, 1), frequency = 252)

# 5️⃣ Split data into 90% training and 10% testing
n_gold <- length(gold_ts)
train_gold <- gold_ts[1:floor(0.9 * n_gold)]
test_gold  <- gold_ts[(floor(0.9 * n_gold) + 1):n_gold]

n_oil <- length(oil_ts)
train_oil <- oil_ts[1:floor(0.9 * n_oil)]
test_oil  <- oil_ts[(floor(0.9 * n_oil) + 1):n_oil]

# 6️⃣ Prepare data for visualization
# Convert xts objects to data frames for ggplot
gold_df <- data.frame(
  Date = as.Date(index(GC_clean)),
  Close = as.numeric(GC_clean$`GC=F.Close`)
)

oil_df <- data.frame(
  Date = as.Date(index(CL_clean)),
  Close = as.numeric(CL_clean$`CL=F.Close`)
)

# 7️⃣ Exploratory visualization
# Gold price trend
ggplot(gold_df, aes(x = Date, y = Close)) +
  geom_line(color = "gold") +
  ggtitle("Gold Price Trend (2018 onwards)") +
  xlab("Date") + ylab("Price (USD)") +
  theme_minimal()

# Oil price trend
ggplot(oil_df, aes(x = Date, y = Close)) +
  geom_line(color = "black") +
  ggtitle("Oil Price Trend (2018 onwards)") +
  xlab("Date") + ylab("Price (USD)") +
  theme_minimal()

# Convert to numeric vector first
gold_ts <- ts(as.numeric(gold_prices), start = c(2018, 1), frequency = 252)
oil_ts  <- ts(as.numeric(oil_prices), start = c(2018, 1), frequency = 252)

# 8️⃣ Decomposition (STL)
gold_decomp <- stl(gold_ts, s.window = "periodic")
oil_decomp  <- stl(oil_ts, s.window = "periodic")

# Plot decompositions
plot(gold_decomp, main="Gold Price Decomposition")
plot(oil_decomp, main="Oil Price Decomposition")

# 9️⃣ ACF and PACF
par(mfrow=c(1,2))
acf(train_gold, main="ACF - Gold")
pacf(train_gold, main="PACF - Gold")

acf(train_oil, main="ACF - Oil")
pacf(train_oil, main="PACF - Oil")
par(mfrow=c(1,1))  # reset layout

# 10️⃣ Detect outliers using residuals
gold_resid <- gold_decomp$time.series[, "remainder"]
oil_resid  <- oil_decomp$time.series[, "remainder"]

# Flag extreme residuals (3 standard deviations)
gold_outliers <- which(abs(gold_resid) > 3*sd(gold_resid))
oil_outliers  <- which(abs(oil_resid) > 3*sd(oil_resid))

# Show dates of outliers
gold_df$Date[gold_outliers]
oil_df$Date[oil_outliers]

library(forecast)

# -------------------
# Gold ARIMA Model
# -------------------
auto_gold <- auto.arima(train_gold)
summary(auto_gold)

# Forecast next 10% (test period)
gold_forecast <- forecast(auto_gold, h=length(test_gold))

# Plot forecast vs actual
plot(gold_forecast)
lines(test_gold, col="red")  # actual test values
legend("topleft", legend=c("Forecast","Actual"), col=c("blue","red"), lty=1)

# Residual diagnostics
checkresiduals(auto_gold)

# -------------------
# Oil ARIMA Model
# -------------------
auto_oil <- auto.arima(train_oil)
summary(auto_oil)

oil_forecast <- forecast(auto_oil, h=length(test_oil))
plot(oil_forecast)
lines(test_oil, col="red")
legend("topleft", legend=c("Forecast","Actual"), col=c("blue","red"), lty=1)
checkresiduals(auto_oil)

# SARIMA – Seasonal ARIMA (if seasonality is significant)
# Gold
auto_sarima_gold <- auto.arima(train_gold, seasonal=TRUE)
summary(auto_sarima_gold)

gold_sarima_forecast <- forecast(auto_sarima_gold, h=length(test_gold))
plot(gold_sarima_forecast)
lines(test_gold, col="red")
legend("topleft", legend=c("Forecast","Actual"), col=c("blue","red"), lty=1)

# Oil
auto_sarima_oil <- auto.arima(train_oil, seasonal=TRUE)
summary(auto_sarima_oil)

oil_sarima_forecast <- forecast(auto_sarima_oil, h=length(test_oil))
plot(oil_sarima_forecast)
lines(test_oil, col="red")
legend("topleft", legend=c("Forecast","Actual"), col=c("blue","red"), lty=1)

library(rugarch)  # for volatility models
install.packages("rugarch")

# Gold GARCH(1,1)
spec_gold <- ugarchspec(
  variance.model = list(model="sGARCH", garchOrder=c(1,1)),
  mean.model     = list(armaOrder=c(1,1))
)
fit_gold <- ugarchfit(spec=spec_gold, data=train_gold)
show(fit_gold)

# Oil GARCH(1,1)
spec_oil <- ugarchspec(
  variance.model = list(model="sGARCH", garchOrder=c(1,1)),
  mean.model     = list(armaOrder=c(1,1))
)
fit_oil <- ugarchfit(spec=spec_oil, data=train_oil)
show(fit_oil)


library(vars)

# Combine series into one data frame
combined_ts <- cbind(Gold=train_gold, Oil=train_oil)

# Fit VAR model
var_model <- VAR(combined_ts, p=5, type="const")  # lag order can be adjusted
summary(var_model)

# Forecast next steps
var_forecast <- predict(var_model, n.ahead=length(test_gold))
plot(var_forecast$fcst$Gold[,1], type="l", col="blue", ylab="Gold Price", xlab="Time")
lines(test_gold, col="red")
legend("topleft", legend=c("Forecast","Actual"), col=c("blue","red"), lty=1)

# Function to compute forecast metrics
forecast_metrics <- function(actual, forecasted) {
  mse  <- mean((actual - forecasted)^2)
  rmse <- sqrt(mse)
  mae  <- mean(abs(actual - forecasted))
  mape <- mean(abs((actual - forecasted)/actual)) * 100
  return(list(MSE=mse, RMSE=rmse, MAE=mae, MAPE=mape))
}

# -------------------
# ARIMA Forecast Evaluation
# -------------------
gold_arima_metrics <- forecast_metrics(test_gold, gold_forecast$mean)
oil_arima_metrics  <- forecast_metrics(test_oil, oil_forecast$mean)

print("Gold ARIMA metrics:")
print(gold_arima_metrics)

print("Oil ARIMA metrics:")
print(oil_arima_metrics)

# -------------------
# SARIMA Forecast Evaluation
# -------------------
gold_sarima_metrics <- forecast_metrics(test_gold, gold_sarima_forecast$mean)
oil_sarima_metrics  <- forecast_metrics(test_oil, oil_sarima_forecast$mean)

print("Gold SARIMA metrics:")
print(gold_sarima_metrics)

print("Oil SARIMA metrics:")
print(oil_sarima_metrics)

# -------------------
# VAR Forecast Evaluation
# -------------------
# Extract Gold forecast from VAR
gold_var_forecast <- var_forecast$fcst$Gold[,1]
gold_var_metrics  <- forecast_metrics(test_gold, gold_var_forecast)
print("Gold VAR metrics:")
print(gold_var_metrics)


install.packages("reticulate")
library(reticulate)

# Pass R objects to Python
py$gold_prices <- as.numeric(GC_clean$`GC=F.Close`)
py$oil_prices  <- as.numeric(CL_clean$`CL=F.Close`)