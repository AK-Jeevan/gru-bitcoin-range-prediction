# This Neural Network uses a GRU-RNN architecture to predict Bitcoin prices based on historical data.

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
import keras
from keras.models import Sequential
from keras.layers import GRU, Dense, Dropout
from keras.callbacks import EarlyStopping

df = pd.read_csv(r"C:\Users\akjee\Documents\AI\NLP\NLP - DL\GRU-RNN\BTC-USD_stock_data.csv")
df["Range"] = df["High"] - df["Low"]
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')
features = ['Open', 'High', 'Low', 'Close', 'Volume']
target = 'Range'

# Normalize features and target
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df[features + [target]])
# Convert back to DataFrame for easier handling
scaled_df = pd.DataFrame(scaled_data, columns=features + [target])

# Define sequence length
sequence_length = 60

X = []
y = []

for i in range(sequence_length, len(scaled_df)):
    X.append(scaled_df[features].iloc[i-sequence_length:i].values)
    
    # Target is the price range on day i
    y.append(scaled_df[target].iloc[i])

X = np.array(X)
y = np.array(y)
print("X shape:", X.shape)  
print("y shape:", y.shape)  # (samples,)

# Split chronologically: 80% train, 20% test
split_index = int(len(X) * 0.8)
X_train, X_test = X[:split_index], X[split_index:]
y_train, y_test = y[:split_index], y[split_index:]

model = Sequential([
    GRU(128, input_shape=(X_train.shape[1], X_train.shape[2]), return_sequences=True),
    Dropout(0.3),
    GRU(units=64),
    Dropout(0.3),
    Dense(1)
])
model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])

early_stopping = EarlyStopping(
    monitor='val_loss',        # monitor validation loss
    patience=6,                # number of epochs with no improvement before stopping
    restore_best_weights=True, # restore model weights from the epoch with the best val_loss
    verbose=1,
    mode ='min'
)

# Train the model
history = model.fit(
    X_train, y_train,
    epochs=60,
    batch_size=32,
    validation_split=0.1,
    verbose=1,
    callbacks=[early_stopping]
)

# Predict on test data
y_pred = model.predict(X_test)

# Create a scaler just for the target column
range_scaler = MinMaxScaler()
range_scaler.fit(df[['Range']])

# Inverse transform predictions and true values
y_pred_rescaled = range_scaler.inverse_transform(y_pred)
y_test_rescaled = range_scaler.inverse_transform(y_test.reshape(-1, 1))

plt.figure(figsize=(12, 6))
plt.plot(y_test_rescaled, label='Actual Range')
plt.plot(y_pred_rescaled, label='Predicted Range')
plt.title('Bitcoin Daily Price Range Prediction')
plt.xlabel('Time')
plt.ylabel('Price Range (USD)')
plt.legend()
plt.show()

from sklearn.metrics import mean_squared_error, mean_absolute_error

rmse = np.sqrt(mean_squared_error(y_test_rescaled, y_pred_rescaled))
mae = mean_absolute_error(y_test_rescaled, y_pred_rescaled)

print(f"RMSE: {rmse:.2f}")
print(f"MAE: {mae:.2f}")
