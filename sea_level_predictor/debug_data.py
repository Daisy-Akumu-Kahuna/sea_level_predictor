import pandas as pd
import numpy as np

def debug_data():
    # Load the data
    df = pd.read_csv('epa-sea-level.csv')
    
    print("=== DATA INFO ===")
    print(f"Shape: {df.shape}")
    print(f"\nColumns: {df.columns.tolist()}")
    print(f"\nFirst 5 rows:")
    print(df.head())
    print(f"\nLast 5 rows:")
    print(df.tail())
    
    # Check for NaN values
    print(f"\nNaN values in 'Year': {df['Year'].isna().sum()}")
    print(f"NaN values in 'CSIRO Adjusted Sea Level': {df['CSIRO Adjusted Sea Level'].isna().sum()}")
    
    # Check data types
    print(f"\nData types:")
    print(df.dtypes)
    
    # Check data from 2000 onwards
    df_recent = df[df['Year'] >= 2000]
    print(f"\nData from 2000 onwards: {len(df_recent)} rows")
    print(f"Year range: {df_recent['Year'].min()} to {df_recent['Year'].max()}")
    print(f"Sea level range: {df_recent['CSIRO Adjusted Sea Level'].min()} to {df_recent['CSIRO Adjusted Sea Level'].max()}")
    
    # Try to perform regression
    from scipy.stats import linregress
    
    print("\n=== REGRESSION TESTS ===")
    
    # All data
    years = df['Year'].values
    sea_level = df['CSIRO Adjusted Sea Level'].values
    slope, intercept, r_value, p_value, std_err = linregress(years, sea_level)
    print(f"All data regression: slope = {slope}, r² = {r_value**2}")
    
    # Data from 2000
    if len(df_recent) > 1:
        years_recent = df_recent['Year'].values
        sea_level_recent = df_recent['CSIRO Adjusted Sea Level'].values
        slope_recent, intercept_recent, r_value_recent, p_value_recent, std_err_recent = linregress(
            years_recent, sea_level_recent
        )
        print(f"Data from 2000: slope = {slope_recent}, r² = {r_value_recent**2}")
    else:
        print("Not enough data from 2000 onwards for regression")
    
    return df

if __name__ == "__main__":
    debug_data()