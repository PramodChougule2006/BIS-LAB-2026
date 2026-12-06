import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from gplearn.genetic import SymbolicRegressor

print("Name: Pramod Subhash Chougule\nUSN: 1BM24CS211\n")

# Step 1: Download stock data
stock = yf.download("RELIANCE.NS",
                    period="2y",
                    auto_adjust=True)

# Step 2: Get closing prices
df = pd.DataFrame()
df["Close"] = stock["Close"].squeeze()

# Step 3: Use previous 3 days to predict next day
df["Day1"] = df["Close"].shift(1)
df["Day2"] = df["Close"].shift(2)
df["Day3"] = df["Close"].shift(3)

df["Target"] = df["Close"]

df = df.dropna()

X = df[["Day1", "Day2", "Day3"]]
y = df["Target"]

# Step 4: Split data into training and testing
split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

# Step 5: Create Genetic Programming model
model = SymbolicRegressor(
    population_size=100,
    generations=10,
    random_state=42
)

# Step 6: Train model
model.fit(X_train, y_train)

print("Model Training Completed!")

# Step 7: Predict stock prices
predicted = model.predict(X_test)

# Step 8: Display simple output
print("\nActual Price     Predicted Price")

for i in range(5):
    print(round(y_test.iloc[i], 2),
          "          ",
          round(predicted[i], 2))

# Step 9: Predict next closing price
last_data = X.iloc[[-1]]

next_price = model.predict(last_data)

print("\nNext Day Predicted Stock Price:")
print(round(next_price[0], 2))

# Step 10: Draw graph
plt.plot(y_test.values[:50], label="Actual Price")
plt.plot(predicted[:50], label="Predicted Price")

plt.title("Stock Market Prediction")
plt.xlabel("Days")
plt.ylabel("Stock Price")
plt.legend()
plt.show()
