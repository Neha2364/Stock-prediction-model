import yfinance as yf
import numpy as np

def get_stock_data(symbol):

    data = yf.download(symbol, period="5y")

    return data['Close'].values


data = get_stock_data("MSFT")

print(data[:10])
def create_dataset(dataset, time_step=60):

    X = []
    y = []

    for i in range(len(dataset) - time_step - 1):

        X.append(dataset[i:(i + time_step)])
        y.append(dataset[i + time_step])

    return np.array(X), np.array(y)


X, y = create_dataset(data)

print("X shape:", X.shape)
print("y shape:", y.shape)