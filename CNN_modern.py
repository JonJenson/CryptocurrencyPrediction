import pandas as pd
import numpy as np
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LeakyReLU, PReLU
from tensorflow.keras.callbacks import CSVLogger, ModelCheckpoint
import h5py
import os
import tensorflow as tf

# Use CNN to capture local temporal dependency of data in risk prediction or other related tasks.
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'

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

# Reshape data for CNN: (samples, timesteps, features)
# Current shape: (samples, 256) -> Target: (samples, 256, 1)
datas = datas.reshape(datas.shape[0], datas.shape[1], 1)
labels = labels.reshape(labels.shape[0], labels.shape[1], 1)

print(f"Data shape after reshape: {datas.shape}")
print(f"Labels shape after reshape: {labels.shape}")

output_file_name='bitcoin2015to2017_close_CNN_2_relu'

step_size = datas.shape[1]  # 256
batch_size= 8
nb_features = datas.shape[2]  # 1

epochs = 100

#split training validation
training_size = int(0.8* datas.shape[0])
training_datas = datas[:training_size,:]
training_labels = labels[:training_size,:]
validation_datas = datas[training_size:,:]
validation_labels = labels[training_size:,:]

print(f"Training data shape: {training_datas.shape}")
print(f"Training labels shape: {training_labels.shape}")

#build model
# 2 layers
model = Sequential()

model.add(Conv1D(activation='relu', input_shape=(step_size, nb_features), strides=3, filters=8, kernel_size=20))
#model.add(PReLU())
model.add(Dropout(0.5))
model.add(Conv1D( strides=4, filters=nb_features, kernel_size=16))

'''
# 3 Layers
model.add(Conv1D(activation='relu', input_shape=(step_size, nb_features), strides=3, filters=8, kernel_size=8))
#model.add(LeakyReLU())
model.add(Dropout(0.5))
model.add(Conv1D(activation='relu', strides=2, filters=8, kernel_size=8))
#model.add(LeakyReLU())
model.add(Dropout(0.5))
model.add(Conv1D( strides=2, filters=nb_features, kernel_size=8))


# 4 layers
model.add(Conv1D(activation='relu', input_shape=(step_size, nb_features), strides=2, filters=8, kernel_size=2))
#model.add(LeakyReLU())
model.add(Dropout(0.5))
model.add(Conv1D(activation='relu', strides=2, filters=8, kernel_size=2))
#model.add(LeakyReLU())
model.add(Dropout(0.5))
model.add(Conv1D(activation='relu', strides=2, filters=8, kernel_size=2))
#model.add(LeakyReLU())
model.add(Dropout(0.5))
model.add(Conv1D( strides=2, filters=nb_features, kernel_size=2))
'''

# Create weights directory if it doesn't exist
os.makedirs('weights', exist_ok=True)

model.compile(loss='mse', optimizer='adam')
print("Model summary:")
model.summary()

print("Starting training...")
model.fit(training_datas, training_labels, verbose=1, batch_size=batch_size,
          validation_data=(validation_datas,validation_labels), epochs=epochs, 
          callbacks=[CSVLogger(output_file_name+'.csv', append=True),
                    ModelCheckpoint('weights/'+output_file_name+'-{epoch:02d}-{val_loss:.5f}.hdf5', 
                                  monitor='val_loss', verbose=1, mode='min')])

# model.fit(datas,labels)
#model.save(output_file_name+'.h5')
print("Training completed successfully!")
