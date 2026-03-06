import numpy as np
import yfinance as yf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler


# Download data
data = yf.download("MSFT", period="5y")

close_data = data['Close'].values.reshape(-1,1)


# Normalize data
scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(close_data)


# Create dataset
def create_dataset(dataset, time_step=60):

    X = []
    y = []

    for i in range(len(dataset)-time_step-1):
        X.append(dataset[i:(i+time_step),0])
        y.append(dataset[i+time_step,0])

    return np.array(X), np.array(y)


X,y = create_dataset(scaled_data)


# reshape for LSTM
X = X.reshape(X.shape[0],X.shape[1],1)


# Build model
model = Sequential()

model.add(LSTM(50, return_sequences=True))
model.add(LSTM(50))
model.add(Dense(1))

model.compile(
    optimizer='adam',
    loss='mean_squared_error'
)


# Train model
model.fit(X,y,epochs=5,batch_size=32)


print("Model training completed")