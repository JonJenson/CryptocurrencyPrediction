#!/usr/bin/env python3
"""
Modernized Past Sampler Script
Creates training samples for predicting future values from past values
"""

import numpy as np
import pandas as pd
import h5py
import os
from sklearn.preprocessing import MinMaxScaler

class PastSampler:
    '''
    Forms training samples for predicting future values from past value
    '''
     
    def __init__(self, N, K, sliding_window = True):
        '''
        Predict K future sample using N previous samples
        '''
        self.K = K
        self.N = N
        self.sliding_window = sliding_window
 
    def transform(self, A):
        M = self.N + self.K     #Number of samples per row (sample + target)
        #indexes
        if self.sliding_window:
            I = np.arange(M) + np.arange(A.shape[0] - M + 1).reshape(-1, 1)
        else:
            if A.shape[0]%M == 0:
                I = np.arange(M)+np.arange(0,A.shape[0],M).reshape(-1,1)
            else:
                I = np.arange(M)+np.arange(0,A.shape[0] -M,M).reshape(-1,1)
            
        B = A[I].reshape(-1, M * A.shape[1], A.shape[2])
        ci = self.N * A.shape[1]    #Number of features per sample
        return B[:, :ci], B[:, ci:] #Sample matrix, Target matrix

def create_training_data():
    """Create training data from CSV file"""
    
    # Data file path
    dfp = 'data/bitcoin2015to2017.csv'
    
    # Check if data file exists
    if not os.path.exists(dfp):
        print(f"❌ Data file {dfp} not found!")
        print("Please run DataCollection_modern.py first to download the data.")
        return False
    
    # Columns of price data to use
    columns = ['Close']
    
    print("Loading data from CSV...")
    df = pd.read_csv(dfp)
    time_stamps = df['Timestamp']
    df = df.loc[:, columns]
    original_df = pd.read_csv(dfp).loc[:, columns]
    
    print(f"Data shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Normalize the data
    print("Normalizing data...")
    scaler = MinMaxScaler()
    for c in columns:
        df[c] = scaler.fit_transform(df[c].values.reshape(-1,1))
    
    # Features are channels
    A = np.array(df)[:,None,:]
    original_A = np.array(original_df)[:,None,:]
    time_stamps = np.array(time_stamps)[:,None,None]
    
    # Make samples of temporal sequences of pricing data (channel)
    NPS, NFS = 256, 16         #Number of past and future samples
    ps = PastSampler(NPS, NFS, sliding_window=False)
    B, Y = ps.transform(A)
    input_times, output_times = ps.transform(time_stamps)
    original_B, original_Y = ps.transform(original_A)
    
    print(f"Input shape: {B.shape}")
    print(f"Output shape: {Y.shape}")
    
    # Save to HDF5 file
    file_name = 'bitcoin2015to2017_close.h5'
    print(f"Saving to {file_name}...")
    
    with h5py.File(file_name, 'w') as f:
        f.create_dataset("inputs", data=B)
        f.create_dataset('outputs', data=Y)
        f.create_dataset("input_times", data=input_times)
        f.create_dataset('output_times', data=output_times)
        f.create_dataset("original_datas", data=np.array(original_df))
        f.create_dataset('original_inputs', data=original_B)
        f.create_dataset('original_outputs', data=original_Y)
    
    print(f"✅ Data saved successfully!")
    print(f"Input samples: {B.shape[0]}")
    print(f"Input features: {B.shape[1]}")
    print(f"Output samples: {Y.shape[0]}")
    print(f"Output features: {Y.shape[1]}")
    
    return True

if __name__ == "__main__":
    print("=== Past Sampler Data Processing ===")
    success = create_training_data()
    
    if success:
        print("\n✅ Data processing completed successfully!")
        print("You can now run the training models:")
        print("  python CNN_modern.py")
        print("  python LSTM_modern.py") 
        print("  python GRU_modern.py")
    else:
        print("\n❌ Data processing failed!")
