#!/usr/bin/env python3
"""
Modernized Data Collection Script
Downloads cryptocurrency data from Poloniex API and saves to CSV
"""

import json
import numpy as np
import os
import pandas as pd
import requests
from urllib.parse import urlencode

def download_crypto_data():
    """Download cryptocurrency data from Poloniex API"""
    
    # Create data directory if it doesn't exist
    os.makedirs('data', exist_ok=True)
    
    # List of cryptocurrencies to download
    coins = ['BTC', 'LTC', 'ETH', 'XMR']
    df_list = []
    
    print("Downloading cryptocurrency data from Poloniex...")
    
    for coin in coins:
        try:
            # Poloniex API URL (using requests instead of urllib2)
            url = 'https://poloniex.com/public'
            params = {
                'command': 'returnChartData',
                'currencyPair': f'USDT_{coin}',
                'start': '1439014500',  # Start date
                'end': '9999999999',    # End date
                'period': '300'        # 5-minute intervals
            }
            
            response = requests.get(url, params=params)
            response.raise_for_status()  # Raise exception for bad status codes
            
            data = response.json()
            df = pd.DataFrame(data)
            print(f"{coin}: {df.shape}")
            df_list.append(df)
            
        except Exception as e:
            print(f"Error downloading {coin} data: {e}")
            continue
    
    # Focus on ETH data for the main dataset
    try:
        print("\nDownloading detailed ETH data...")
        url = 'https://poloniex.com/public'
        params = {
            'command': 'returnChartData',
            'currencyPair': 'USDT_ETH',
            'start': '1356998100',  # Earlier start date for ETH
            'end': '9999999999',
            'period': '300'
        }
        
        response = requests.get(url, params=params)
        response.raise_for_status()
        
        data = response.json()
        df = pd.DataFrame(data)
        
        # Rename columns to match expected format
        original_columns = ['close', 'date', 'high', 'low', 'open']
        new_columns = ['Close', 'Timestamp', 'High', 'Low', 'Open']
        
        df = df.loc[:, original_columns]
        df.columns = new_columns
        
        print(f"ETH data shape: {df.shape}")
        print("Sample data:")
        print(df.head())
        
        # Save to CSV
        output_file = 'data/bitcoin2015to2017.csv'
        df.to_csv(output_file, index=None)
        print(f"\nData saved to {output_file}")
        
        return df
        
    except Exception as e:
        print(f"Error downloading ETH data: {e}")
        return None

if __name__ == "__main__":
    print("=== Cryptocurrency Data Collection ===")
    df = download_crypto_data()
    
    if df is not None:
        print("\n✅ Data collection completed successfully!")
        print(f"Total records: {len(df)}")
        print(f"Date range: {df['Timestamp'].min()} to {df['Timestamp'].max()}")
    else:
        print("\n❌ Data collection failed!")
