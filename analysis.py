import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import os

output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)

# STEP 1: LOAD DATA

trades = pd.read_csv("data/historical_data.csv")
sentiment = pd.read_csv("data/fear_greed_index.csv")

print("Trades Columns:\n", trades.columns)
print("Sentiment Columns:\n", sentiment.columns)


# STEP 2: DATA CLEANING


# Convert timestamp
trades['date'] = pd.to_datetime(trades['Timestamp'], unit='ms').dt.date
sentiment['date'] = pd.to_datetime(sentiment['date']).dt.date

# Merge
merged = pd.merge(trades, sentiment, on='date')

# Win column
merged['win'] = merged['Closed PnL'] > 0

print("\nMerged Data:\n", merged.head())


# STEP 3: ANALYSIS

# 1. Profit vs Sentiment
pnl_by_sentiment = merged.groupby('classification')['Closed PnL'].mean()
print("\nPnL by Sentiment:\n", pnl_by_sentiment)

# 2. Win Rate
win_rate = merged.groupby('classification')['win'].mean()
print("\nWin Rate:\n", win_rate)

# 3. Buy/Sell behavior
buy_sell = pd.crosstab(merged['classification'], merged['Side'])
print("\nBuy/Sell:\n", buy_sell)

# 4. Top Traders
top_traders = merged.groupby('Account')['Closed PnL'].sum().nlargest(10)
print("\nTop Traders:\n", top_traders)


# STEP 4: VISUALIZATION

plt.figure()
sns.boxplot(x='classification', y='Closed PnL', data=merged)
plt.title("PnL Distribution by Sentiment")
plt.savefig(os.path.join(output_dir, "pnl_distribution.png"))

plt.figure()
sns.barplot(x='classification', y='win', data=merged)
plt.title("Win Rate by Sentiment")
plt.savefig(os.path.join(output_dir, "win_rate.png"))

pnl_by_sentiment.to_csv(os.path.join(output_dir, "pnl_summary.csv"))
win_rate.to_csv(os.path.join(output_dir, "win_rate.csv"))


# STEP 5: OPTIONAL SAFE LEVERAGE CHECK


if 'leverage' in merged.columns:
    plt.figure()
    sns.barplot(x='classification', y='leverage', data=merged)
    plt.title("Leverage by Sentiment")
    plt.savefig("leverage.png")
else:
    print("\n No leverage column found — skipping leverage analysis")


plt.close()

# STEP 6: SAVE

merged.to_csv(os.path.join(output_dir, "final_merged_data.csv"), index=False)

print("\n Yayyy, Analysis Complete!")