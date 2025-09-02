import pandas as pd
import numpy as np
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten, Reshape
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LeakyReLU
from tensorflow.keras.layers import GRU
from tensorflow.keras.callbacks import CSVLogger, ModelCheckpoint
import h5py
import os
import tensorflow as tf

# Modern TensorFlow 2.x GPU configuration
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

# Check if data file exists
data_file = 'bitcoin2015to2017_close.h5'
if not os.path.exists(data_file):
    print(f"Data file {data_file} not found. Please ensure the data file exists.")
    exit(1)

try:
    with h5py.File(data_file, 'r') as hf:
        # Modern h5py syntax - use [:] instead of .value
        datas = hf['inputs'][:]
        labels = hf['outputs'][:]
except Exception as e:
    print(f"Error reading data file: {e}")
    exit(1)

# Reshape data for GRU: (samples, timesteps, features)
# Current shape: (samples, 256) -> Target: (samples, 256, 1)
datas = datas.reshape(datas.shape[0], datas.shape[1], 1)
labels = labels.reshape(labels.shape[0], labels.shape[1], 1)

print(f"Data shape after reshape: {datas.shape}")
print(f"Labels shape after reshape: {labels.shape}")

output_file_name='bitcoin2015to2017_close_GRU_1_tanh_relu_'

step_size = datas.shape[1]  # 256
units= 50
batch_size = 8
nb_features = datas.shape[2]  # 1
epochs = 100
output_size=16

#split training validation
training_size = int(0.8* datas.shape[0])
training_datas = datas[:training_size,:]
training_labels = labels[:training_size,:,0]  # Remove last dimension for GRU
validation_datas = datas[training_size:,:]
validation_labels = labels[training_size:,:,0]  # Remove last dimension for GRU

print(f"Training data shape: {training_datas.shape}")
print(f"Training labels shape: {training_labels.shape}")

#build model
model = Sequential()
# Note: CuDNNGRU is now just GRU with GPU acceleration automatically handled
model.add(GRU(units=units, input_shape=(step_size,nb_features), return_sequences=False))
model.add(Activation('tanh'))
model.add(Dropout(0.2))
model.add(Dense(output_size))
model.add(Activation('relu'))
model.compile(loss='mse', optimizer='adam')

# Create weights directory if it doesn't exist
os.makedirs('weights', exist_ok=True)

print("Model summary:")
model.summary()

print("Starting training...")
model.fit(training_datas, training_labels, batch_size=batch_size,
          validation_data=(validation_datas,validation_labels), epochs=epochs, 
          callbacks=[CSVLogger(output_file_name+'.csv', append=True),
                    ModelCheckpoint('weights/'+output_file_name+'-{epoch:02d}-{val_loss:.5f}.hdf5', 
                                  monitor='val_loss', verbose=1, mode='min')])

# model.fit(datas,labels)
#model.save(output_file_name+'.h5')
print("Training completed successfully!")