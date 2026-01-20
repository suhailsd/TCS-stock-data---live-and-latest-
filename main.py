# ============================================================
# STEP 1: IMPORT REQUIRED LIBRARIES
# We import libraries needed for data manipulation and plotting
# ============================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# STEP 2: LOAD ALL CSV FILES
# history  -> historical stock price data
# actions  -> dividends and stock split data
# info     -> company background information
# ============================================================
history = pd.read_csv("TCS_stock_history.csv")
actions = pd.read_csv("TCS_stock_action.csv")
info = pd.read_csv("TCS_stock_info.csv")


# ============================================================
# STEP 3: INITIAL DATA INSPECTION
# Understand structure, columns, data types, and size
# ============================================================
print("HISTORY DATASET INFO")
history.info()

print("\nACTIONS DATASET INFO")
actions.info()

print("\nCOMPANY INFORMATION")
print(info.T)   # Transpose for better readability


# ============================================================
# STEP 4: DATA CLEANING & PREPROCESSING
# Convert Date columns to datetime format for time-series analysis
# ============================================================
history['Date'] = pd.to_datetime(history['Date'])
actions['Date'] = pd.to_datetime(actions['Date'])

# Fill missing values
# Missing dividends/splits mean no corporate action on that day
history.fillna(0, inplace=True)
actions.fillna(0, inplace=True)


# ============================================================
# STEP 5: PRICE TREND ANALYSIS
# Analyze how TCS closing price changes over time
# ============================================================
plt.figure()
plt.plot(history['Date'], history['Close'])
plt.title("TCS Closing Price Trend Over Time")
plt.xlabel("Date")
plt.ylabel("Closing Price")
plt.show()


# ============================================================
# STEP 6: DAILY RETURNS ANALYSIS
# Calculate percentage change in closing price
# Used to analyze profitability and risk
# ============================================================
history['Daily_Return'] = history['Close'].pct_change()

# Display statistical summary of daily returns
print("\nDaily Return Statistics")
print(history['Daily_Return'].describe())

plt.figure()
plt.plot(history['Date'], history['Daily_Return'])
plt.title("Daily Returns Over Time")
plt.xlabel("Date")
plt.ylabel("Daily Return")
plt.show()


# ============================================================
# STEP 7: VOLATILITY ANALYSIS
# Volatility is calculated as the difference between High and Low prices
# This shows daily price fluctuation (risk)
# ============================================================
history['Volatility'] = history['High'] - history['Low']

plt.figure()
plt.plot(history['Date'], history['Volatility'])
plt.title("Daily Volatility (High - Low)")
plt.xlabel("Date")
plt.ylabel("Volatility")
plt.show()


# ============================================================
# STEP 8: VOLUME ANALYSIS
# Analyze trading activity and investor participation
# ============================================================
plt.figure()
plt.plot(history['Date'], history['Volume'])
plt.title("Trading Volume Over Time")
plt.xlabel("Date")
plt.ylabel("Volume")
plt.show()

# Check correlation between volume and daily return
print("\nCorrelation between Volume and Daily Return")
print(history[['Volume', 'Daily_Return']].corr())


# ============================================================
# STEP 9: MOVING AVERAGES ANALYSIS
# Moving averages help identify long-term trends
# 50-day MA -> short-term trend
# 200-day MA -> long-term trend
# ============================================================
history['MA50'] = history['Close'].rolling(window=50).mean()
history['MA200'] = history['Close'].rolling(window=200).mean()

plt.figure()
plt.plot(history['Date'], history['Close'], label='Close Price')
plt.plot(history['Date'], history['MA50'], label='50-Day MA')
plt.plot(history['Date'], history['MA200'], label='200-Day MA')
plt.legend()
plt.title("Moving Average Trend Analysis")
plt.xlabel("Date")
plt.ylabel("Price")
plt.show()


# ============================================================
# STEP 10: DIVIDEND ANALYSIS (FROM ACTIONS DATASET)
# Identify dates when dividends were paid
# ============================================================
dividends = actions[actions['Dividends'] > 0]

print("\nDividend Payment Events")
print(dividends)


# ============================================================
# STEP 11: STOCK SPLIT ANALYSIS
# Identify dates when stock splits occurred
# ============================================================
splits = actions[actions['Stock Splits'] > 0]

print("\nStock Split Events")
print(splits)


# ============================================================
# STEP 12: MERGE HISTORY AND ACTIONS DATA
# Combine stock prices with corporate actions for event analysis
# ============================================================
# STEP 12: MERGE HISTORY AND ACTIONS DATA
merged = pd.merge(history, actions, on='Date', how='left')

# Rename columns from actions dataset to avoid confusion
merged.rename(columns={
    'Dividends_y': 'Dividends',
    'Stock Splits_y': 'Stock_Splits'
}, inplace=True)

# Fill missing values after merge
merged.fillna(0, inplace=True)



# ============================================================
# STEP 13: PRICE BEHAVIOR ON DIVIDEND DAYS
# Analyze how stock price behaves on dividend payout dates
# ============================================================
dividend_days = merged[merged['Dividends'] > 0]

print("\nStock Prices on Dividend Days")
print(dividend_days[['Date', 'Close', 'Dividends']])


# ============================================================
# STEP 14: ROLLING VOLATILITY (RISK ANALYSIS)
# Calculate 30-day rolling standard deviation of daily returns
# ============================================================
history['Rolling_Std_30'] = history['Daily_Return'].rolling(window=30).std()

plt.figure()
plt.plot(history['Date'], history['Rolling_Std_30'])
plt.title("30-Day Rolling Volatility")
plt.xlabel("Date")
plt.ylabel("Rolling Standard Deviation")
plt.show()


# ============================================================
# STEP 15: PREPARE DATA FOR MACHINE LEARNING / FORECASTING
# Create lag feature (previous day's close)
# ============================================================
history['Prev_Close'] = history['Close'].shift(1)

# Remove rows with missing values after shifting
final_df = history.dropna()

print("\nFinal Dataset Ready for ML / Forecasting")
print(final_df.head())


# ============================================================
# STEP 16: FINAL DATA SUMMARY
# Statistical overview of final processed dataset
# ============================================================
print("\nFinal Dataset Description")
print(final_df.describe())

print("\nTCS STOCK DATA ANALYSIS COMPLETED SUCCESSFULLY")
