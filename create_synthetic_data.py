#!/usr/bin/env python3
"""
Create Synthetic Cryptocurrency Data for Testing
Generates realistic-looking cryptocurrency price data for model testing
"""

import numpy as np
import pandas as pd
import h5py
import os
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler

def generate_synthetic_crypto_data():
    """Generate synthetic cryptocurrency price data"""
    
    # Create data directory
    os.makedirs('data', exist_ok=True)
    
    print("Generating synthetic cryptocurrency data...")
    
    # Generate realistic price data
    np.random.seed(42)  # For reproducible results
    
    # Time parameters
    start_date = datetime(2015, 1, 1)
    end_date = datetime(2017, 12, 31)
    interval_minutes = 5
    
    # Calculate number of data points
    total_minutes = int((end_date - start_date).total_seconds() / 60)
    n_points = total_minutes // interval_minutes
    
    # Generate timestamps
    timestamps = [start_date + timedelta(minutes=i*interval_minutes) for i in range(n_points)]
    unix_timestamps = [int(ts.timestamp()) for ts in timestamps]
    
    # Generate price data with realistic patterns
    # Start with a base price
    base_price = 300.0  # Starting price in USD
    
    # Add trend component (overall growth)
    trend = np.linspace(0, 2, n_points)  # 2x growth over the period
    
    # Add volatility component
    volatility = np.random.normal(0, 0.02, n_points)  # 2% daily volatility
    
    # Add cyclical component (weekly patterns)
    weekly_cycle = 0.1 * np.sin(2 * np.pi * np.arange(n_points) / (7 * 24 * 12))  # Weekly cycle
    
    # Add random walk component
    random_walk = np.cumsum(np.random.normal(0, 0.01, n_points))
    
    # Combine all components
    price_multiplier = 1 + trend + volatility + weekly_cycle + random_walk * 0.1
    prices = base_price * price_multiplier
    
    # Ensure prices are positive
    prices = np.maximum(prices, 50.0)
    
    # Generate OHLC data
    high_prices = prices * (1 + np.abs(np.random.normal(0, 0.01, n_points)))
    low_prices = prices * (1 - np.abs(np.random.normal(0, 0.01, n_points)))
    open_prices = prices * (1 + np.random.normal(0, 0.005, n_points))
    
    # Create DataFrame
    df = pd.DataFrame({
        'Close': prices,
        'Open': open_prices,
        'High': high_prices,
        'Low': low_prices,
        'Timestamp': unix_timestamps
    })
    
    # Save to CSV
    output_file = 'data/bitcoin2015to2017.csv'
    df.to_csv(output_file, index=None)
    
    print(f"✅ Synthetic data generated!")
    print(f"Data points: {len(df)}")
    print(f"Date range: {start_date.date()} to {end_date.date()}")
    print(f"Price range: ${df['Close'].min():.2f} to ${df['Close'].max():.2f}")
    print(f"Saved to: {output_file}")
    
    return df

def create_training_samples():
    """Create training samples from the synthetic data"""
    
    # Load the CSV data
    dfp = 'data/bitcoin2015to2017.csv'
    
    if not os.path.exists(dfp):
        print("❌ CSV file not found. Please run data generation first.")
        return False
    
    # Columns to use
    columns = ['Close']
    
    print("Creating training samples...")
    df = pd.read_csv(dfp)
    time_stamps = df['Timestamp']
    df = df.loc[:, columns]
    original_df = df.copy()
    
    # Normalize the data
    scaler = MinMaxScaler()
    for c in columns:
        df[c] = scaler.fit_transform(df[c].values.reshape(-1,1))
    
    # Reshape for PastSampler
    A = np.array(df)[:,None,:]
    original_A = np.array(original_df)[:,None,:]
    time_stamps = np.array(time_stamps)[:,None,None]
    
    # Create samples: 256 past points → 16 future points
    NPS, NFS = 256, 16  # Number of past and future samples
    
    # Simple sliding window approach
    M = NPS + NFS
    samples = []
    targets = []
    input_times = []
    output_times = []
    
    for i in range(len(A) - M + 1):
        sample = A[i:i+NPS]
        target = A[i+NPS:i+NPS+NFS]
        time_sample = time_stamps[i:i+NPS]
        time_target = time_stamps[i+NPS:i+NPS+NFS]
        
        samples.append(sample.flatten())
        targets.append(target.flatten())
        input_times.append(time_sample.flatten())
        output_times.append(time_target.flatten())
    
    B = np.array(samples)
    Y = np.array(targets)
    input_times = np.array(input_times)
    output_times = np.array(output_times)
    
    # Create original versions (non-normalized)
    original_samples = []
    original_targets = []
    
    for i in range(len(original_A) - M + 1):
        sample = original_A[i:i+NPS]
        target = original_A[i+NPS:i+NPS+NFS]
        
        original_samples.append(sample.flatten())
        original_targets.append(target.flatten())
    
    original_B = np.array(original_samples)
    original_Y = np.array(original_targets)
    
    print(f"Input shape: {B.shape}")
    print(f"Output shape: {Y.shape}")
    
    # Save to HDF5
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
    
    print(f"✅ Training data created successfully!")
    print(f"Training samples: {B.shape[0]}")
    print(f"Input features: {B.shape[1]}")
    print(f"Output features: {Y.shape[1]}")
    
    return True

if __name__ == "__main__":
    print("=== Synthetic Data Generation ===")
    
    # Generate synthetic data
    df = generate_synthetic_crypto_data()
    
    # Create training samples
    success = create_training_samples()
    
    if success:
        print("\n✅ All data preparation completed!")
        print("You can now run the training models:")
        print("  python CNN_modern.py")
        print("  python LSTM_modern.py")
        print("  python GRU_modern.py")
    else:
        print("\n❌ Data preparation failed!")
