import unittest
import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np
from scipy.stats import linregress
from sea_level_predictor import draw_plot

class SeaLevelPredictorTest(unittest.TestCase):
    def setUp(self):
        """Set up test fixtures"""
        self.df = pd.read_csv('epa-sea-level.csv')
        # Clean data - remove NaN values
        self.df = self.df.dropna(subset=['CSIRO Adjusted Sea Level'])
        
    def test_data_loading(self):
        """Test that data is loaded correctly"""
        self.assertIsInstance(self.df, pd.DataFrame, "Data should be loaded as a pandas DataFrame")
        self.assertTrue('Year' in self.df.columns, "Data should have 'Year' column")
        self.assertTrue('CSIRO Adjusted Sea Level' in self.df.columns, 
                       "Data should have 'CSIRO Adjusted Sea Level' column")
        self.assertEqual(self.df['Year'].min(), 1880, "Data should start from 1880")
        
    def test_plot_creation(self):
        """Test that plot is created correctly"""
        fig = draw_plot()
        self.assertIsInstance(fig, plt.Figure, "Function should return a matplotlib Figure object")
        self.assertTrue(os.path.exists('sea_level_plot.png'), "Plot should be saved as 'sea_level_plot.png'")
        
    def test_linear_regression_all_data(self):
        """Test linear regression using all data"""
        # Get clean data
        years = self.df['Year'].values
        sea_level = self.df['CSIRO Adjusted Sea Level'].values
        
        slope, intercept, r_value, p_value, std_err = linregress(years, sea_level)
        
        # Check that slope is positive (sea level rising)
        self.assertGreater(slope, 0, "Slope should be positive (sea level rising)")
        self.assertIsNotNone(slope, "Slope should not be None")
        self.assertFalse(np.isnan(slope), "Slope should not be NaN")
        
        # Calculate prediction for 2050
        pred_2050 = slope * 2050 + intercept
        
        # Sea level should be higher in 2050 than in 1880
        pred_1880 = slope * 1880 + intercept
        self.assertGreater(pred_2050, pred_1880, "Sea level should be higher in 2050 than in 1880")
        
        # Reasonable prediction range (between 5 and 20 inches of rise since 1880)
        total_rise = pred_2050 - pred_1880
        self.assertGreater(total_rise, 5, "Total rise should be more than 5 inches")
        self.assertLess(total_rise, 20, "Total rise should be less than 20 inches")
        
    def test_linear_regression_since_2000(self):
        """Test linear regression using data since 2000"""
        # Get data from 2000 onwards, drop any NaN values
        df_recent = self.df[self.df['Year'] >= 2000].dropna(subset=['CSIRO Adjusted Sea Level'])
        
        # Check if we have enough data
        if len(df_recent) > 1:
            years = df_recent['Year'].values
            sea_level = df_recent['CSIRO Adjusted Sea Level'].values
            
            slope, intercept, r_value, p_value, std_err = linregress(years, sea_level)
            
            # Check that slope is positive (sea level rising)
            self.assertGreater(slope, 0, "Slope should be positive (sea level rising)")
            self.assertIsNotNone(slope, "Slope should not be None")
            self.assertFalse(np.isnan(slope), "Slope should not be NaN")
            
            # Calculate prediction for 2050
            pred_2050 = slope * 2050 + intercept
            
            # Sea level should be higher in 2050 than in 2000
            pred_2000 = slope * 2000 + intercept
            self.assertGreater(pred_2050, pred_2000, "Sea level should be higher in 2050 than in 2000")
            
            # Reasonable prediction for rise since 2000 (between 1 and 15 inches)
            total_rise = pred_2050 - pred_2000
            self.assertGreater(total_rise, 1, "Total rise since 2000 should be more than 1 inch")
            self.assertLess(total_rise, 15, "Total rise since 2000 should be less than 15 inches")
        else:
            self.skipTest("Not enough valid data from year 2000 onwards")
        
    def test_plot_elements(self):
        """Test that plot contains required elements"""
        fig = draw_plot()
        
        # Get the axes
        ax = fig.axes[0]
        
        # Check axis labels
        self.assertEqual(ax.get_xlabel(), 'Year', "X-axis should be labeled 'Year'")
        self.assertEqual(ax.get_ylabel(), 'Sea Level (inches)', 
                        "Y-axis should be labeled 'Sea Level (inches)'")
        self.assertEqual(ax.get_title(), 'Rise in Sea Level', 
                        "Title should be 'Rise in Sea Level'")
        
        # Check that there are lines (scatter points and regression lines)
        lines = ax.get_lines()
        self.assertGreater(len(lines), 2, "Should have at least scatter plot and two regression lines")

def run_tests():
    """Run the unit tests"""
    suite = unittest.TestLoader().loadTestsFromTestCase(SeaLevelPredictorTest)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result

if __name__ == "__main__":
    run_tests()