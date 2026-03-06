import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

import sys


if len(sys.argv) > 1:
    symbol = sys.argv[1]
else:
    symbol = "MSFT"
    print(" MSFT stock prediction")
data = yf.download(symbol, period="5y")
if data.empty:
    print("Stock data not found. Please enter a valid symbol.")
    exit()

print(f"\nPredicting next 7 days for {symbol}")

close_prices = data["Close"].dropna().values.reshape(-1,1)

# scale data
scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(close_prices)

# dataset creation
def create_dataset(dataset, time_step=60):

    X = []
    y = []

    for i in range(len(dataset) - time_step - 1):
        X.append(dataset[i:(i + time_step), 0])
        y.append(dataset[i + time_step, 0])

    return np.array(X), np.array(y)

X,y = create_dataset(scaled_data)

X = X.reshape(X.shape[0],X.shape[1],1)

# build model
model = Sequential()

model.add(LSTM(50, return_sequences=True))
model.add(LSTM(50))
model.add(Dense(1))

model.compile(optimizer='adam',loss='mean_squared_error')

model.fit(X, y, epochs=5, batch_size=32, verbose=0)

future_days = 7

current_input = scaled_data[-60:]
current_input = current_input.reshape(1, 60, 1)

predictions = []

for i in range(future_days):

    pred = model.predict(current_input)

    predictions.append(pred[0][0])

    # reshape prediction properly
    pred_reshaped = pred.reshape(1,1,1)

    current_input = np.concatenate(
        (current_input[:,1:,:], pred_reshaped),
        axis=1
    )

predictions = scaler.inverse_transform(
    np.array(predictions).reshape(-1,1)
)

print("Next 7 days microsoft stock prediction:")

for i, price in enumerate(predictions):
    print(f"Day {i+1}: ${price[0]:.2f}")
import matplotlib.pyplot as plt

plt.plot(predictions, marker='o')
plt.title(f"{symbol} Stock Prediction (Next 7 Days)")
plt.xlabel("Day")
plt.ylabel("Price ($)")
plt.grid(True)
plt.show()
