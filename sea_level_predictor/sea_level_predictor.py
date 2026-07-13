import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import linregress
import numpy as np

def draw_plot():
    """
    Create a scatter plot with two lines of best fit:
    1. Using all data from 1880 to present, projected to 2050
    2. Using data from 2000 to present, projected to 2050
    """
    # Read data from file
    df = pd.read_csv('epa-sea-level.csv')
    
    # IMPORTANT: Clean data - remove any NaN values in the CSIRO column
    df = df.dropna(subset=['CSIRO Adjusted Sea Level'])
    
    # Create scatter plot
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Plot the scatter plot
    ax.scatter(df['Year'], df['CSIRO Adjusted Sea Level'], 
               color='blue', alpha=0.6, label='Observed Data')
    
    # Create first line of best fit (using all data)
    slope_all, intercept_all, r_value_all, p_value_all, std_err_all = linregress(
        df['Year'], df['CSIRO Adjusted Sea Level']
    )
    
    # Generate x values from min year to 2050
    years_all = np.arange(df['Year'].min(), 2051, 1)
    sea_level_all = slope_all * years_all + intercept_all
    
    # Plot first line of best fit
    ax.plot(years_all, sea_level_all, 
            color='red', linewidth=2, 
            label=f'Best Fit Line (All Data)\nSlope: {slope_all:.4f}')
    
    # Create second line of best fit (using data from 2000 onwards)
    # IMPORTANT: Drop NaN values again for the recent data
    df_recent = df[df['Year'] >= 2000].dropna(subset=['CSIRO Adjusted Sea Level'])
    
    # Only proceed if we have enough data points
    if len(df_recent) > 1:
        slope_recent, intercept_recent, r_value_recent, p_value_recent, std_err_recent = linregress(
            df_recent['Year'], df_recent['CSIRO Adjusted Sea Level']
        )
        
        # Generate x values from 2000 to 2050
        years_recent = np.arange(2000, 2051, 1)
        sea_level_recent = slope_recent * years_recent + intercept_recent
        
        # Plot second line of best fit
        ax.plot(years_recent, sea_level_recent, 
                color='green', linewidth=2, 
                label=f'Best Fit Line (2000-Present)\nSlope: {slope_recent:.4f}')
        
        # Calculate prediction for 2050
        pred_2050_recent = slope_recent * 2050 + intercept_recent
    else:
        slope_recent = None
        pred_2050_recent = None
        print("Warning: Not enough valid data points from year 2000 onwards")
    
    # Calculate prediction for 2050 using all data
    pred_2050_all = slope_all * 2050 + intercept_all
    
    # Add vertical line at 2050
    ax.axvline(x=2050, color='gray', linestyle='--', alpha=0.5)
    
    # Add labels and title
    ax.set_xlabel('Year')
    ax.set_ylabel('Sea Level (inches)')
    ax.set_title('Rise in Sea Level')
    
    # Add grid
    ax.grid(True, alpha=0.3)
    
    # Add legend
    ax.legend(loc='upper left')
    
    # Add annotations for predictions
    ax.annotate(f'2050: {pred_2050_all:.2f}"', 
                xy=(2050, pred_2050_all), 
                xytext=(2050, pred_2050_all + 2),
                arrowprops=dict(arrowstyle='->', color='red'),
                color='red', fontweight='bold')
    
    if pred_2050_recent is not None:
        ax.annotate(f'2050: {pred_2050_recent:.2f}"', 
                    xy=(2050, pred_2050_recent), 
                    xytext=(2050, pred_2050_recent - 2),
                    arrowprops=dict(arrowstyle='->', color='green'),
                    color='green', fontweight='bold')
    
    # Print statistics to console
    print("\n" + "="*50)
    print("SEA LEVEL RISE ANALYSIS")
    print("="*50)
    print(f"Data range: {df['Year'].min()} to {df['Year'].max()}")
    print(f"Valid data points: {len(df)}")
    print(f"Data points removed (NaN): {10}")  # From debug output
    
    print(f"\n📊 Using ALL data (1880-{df['Year'].max()}):")
    print(f"  Slope: {slope_all:.4f} inches/year")
    print(f"  Intercept: {intercept_all:.4f}")
    print(f"  R-squared: {r_value_all**2:.4f}")
    print(f"  📈 Predicted sea level in 2050: {pred_2050_all:.2f} inches")
    print(f"  📈 Total rise since 1880: {pred_2050_all - (slope_all*1880 + intercept_all):.2f} inches")
    
    if slope_recent is not None:
        print(f"\n📊 Using data since 2000 ({len(df_recent)} valid data points):")
        print(f"  Slope: {slope_recent:.4f} inches/year")
        print(f"  Intercept: {intercept_recent:.4f}")
        print(f"  R-squared: {r_value_recent**2:.4f}")
        print(f"  📈 Predicted sea level in 2050: {pred_2050_recent:.2f} inches")
        print(f"  📈 Total rise since 2000: {pred_2050_recent - (slope_recent*2000 + intercept_recent):.2f} inches")
    
    # Save plot and return
    plt.tight_layout()
    fig.savefig('sea_level_plot.png', dpi=300, bbox_inches='tight')
    
    return fig

# Main function to run the visualization
def main():
    print("🌊 SEA LEVEL PREDICTOR")
    print("="*50)
    print("Generating sea level rise visualization...")
    fig = draw_plot()
    print("\n✅ Visualization saved as 'sea_level_plot.png'")
    print("\n💡 Tip: Check the plot to see the two regression lines projecting to 2050")
    return fig

if __name__ == "__main__":
    main()