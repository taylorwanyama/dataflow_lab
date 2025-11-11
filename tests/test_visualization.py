"""
Unit tests for visualization module
"""
import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path


project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from modules.visualization import (
    create_histogram,
    create_box_plot,
    create_scatter_plot,
    create_bar_chart,
    create_heatmap
)
from utils.validators import validate_visualization_params


class TestVisualizationValidation:
    """Test visualization parameter validation"""
    
    def test_valid_scatter_params(self):
        """Test valid scatter plot parameters"""
        df = pd.DataFrame({
            'A': [1, 2, 3, 4, 5],
            'B': [2, 4, 6, 8, 10]
        })
        
        is_valid, error = validate_visualization_params(
            df, 'scatter', x_col='A', y_col='B'
        )
        
        assert is_valid == True
        assert error is None
    
    def test_invalid_scatter_missing_y(self):
        """Test invalid scatter plot - missing y column"""
        df = pd.DataFrame({
            'A': [1, 2, 3, 4, 5],
            'B': [2, 4, 6, 8, 10]
        })
        
        is_valid, error = validate_visualization_params(
            df, 'scatter', x_col='A', y_col=None
        )
        
        assert is_valid == False
        assert error is not None
    
    def test_valid_heatmap_params(self):
        """Test valid heatmap parameters"""
        df = pd.DataFrame({
            'A': [1, 2, 3, 4, 5],
            'B': [2, 4, 6, 8, 10],
            'C': [1.5, 3.0, 4.5, 6.0, 7.5]
        })
        
        is_valid, error = validate_visualization_params(
            df, 'heatmap', columns=['A', 'B', 'C']
        )
        
        assert is_valid == True
        assert error is None
    
    def test_invalid_heatmap_insufficient_columns(self):
        """Test invalid heatmap - insufficient columns"""
        df = pd.DataFrame({
            'A': [1, 2, 3, 4, 5]
        })
        
        is_valid, error = validate_visualization_params(
            df, 'heatmap', columns=['A']
        )
        
        assert is_valid == False
        assert "at least 2" in error.lower()


class TestHistogram:
    """Test histogram creation"""
    
    def test_create_histogram_basic(self):
        """Test basic histogram creation"""
        df = pd.DataFrame({
            'A': np.random.randn(100)
        })
        
        fig = create_histogram(df, 'A', bins=20)
        
        assert fig is not None
        assert len(fig.data) > 0
    
    def test_create_histogram_with_bins(self):
        """Test histogram with custom bins"""
        df = pd.DataFrame({
            'A': range(100)
        })
        
        fig = create_histogram(df, 'A', bins=10)
        
        assert fig is not None


class TestBoxPlot:
    """Test box plot creation"""
    
    def test_create_box_plot_single_column(self):
        """Test box plot with single column"""
        df = pd.DataFrame({
            'A': np.random.randn(100),
            'B': np.random.randn(100)
        })
        
        fig = create_box_plot(df, ['A'])
        
        assert fig is not None
        assert len(fig.data) >= 1
    
    def test_create_box_plot_multiple_columns(self):
        """Test box plot with multiple columns"""
        df = pd.DataFrame({
            'A': np.random.randn(100),
            'B': np.random.randn(100),
            'C': np.random.randn(100)
        })
        
        fig = create_box_plot(df, ['A', 'B', 'C'])
        
        assert fig is not None
        assert len(fig.data) == 3


class TestScatterPlot:
    """Test scatter plot creation"""
    
    def test_create_scatter_plot_basic(self):
        """Test basic scatter plot"""
        df = pd.DataFrame({
            'X': range(10),
            'Y': range(10, 20)
        })
        
        fig = create_scatter_plot(df, 'X', 'Y')
        
        assert fig is not None
        assert len(fig.data) > 0
    
    def test_create_scatter_plot_with_color(self):
        """Test scatter plot with color encoding"""
        df = pd.DataFrame({
            'X': range(10),
            'Y': range(10, 20),
            'Category': ['A', 'B'] * 5
        })
        
        fig = create_scatter_plot(df, 'X', 'Y', color_col='Category')
        
        assert fig is not None


class TestBarChart:
    """Test bar chart creation"""
    
    def test_create_bar_chart_vertical(self):
        """Test vertical bar chart"""
        df = pd.DataFrame({
            'Category': ['A', 'B', 'C', 'D'],
            'Value': [10, 20, 15, 25]
        })
        
        fig = create_bar_chart(df, 'Category', 'Value', orientation='v')
        
        assert fig is not None
        assert len(fig.data) > 0
    
    def test_create_bar_chart_horizontal(self):
        """Test horizontal bar chart"""
        df = pd.DataFrame({
            'Category': ['A', 'B', 'C', 'D'],
            'Value': [10, 20, 15, 25]
        })
        
        fig = create_bar_chart(df, 'Category', 'Value', orientation='h')
        
        assert fig is not None


class TestHeatmap:
    """Test heatmap creation"""
    
    def test_create_heatmap_basic(self):
        """Test basic heatmap"""
        df = pd.DataFrame({
            'A': np.random.randn(20),
            'B': np.random.randn(20),
            'C': np.random.randn(20)
        })
        
        fig = create_heatmap(df, ['A', 'B', 'C'])
        
        assert fig is not None
        assert len(fig.data) > 0
    
    def test_create_heatmap_correlation(self):
        """Test correlation heatmap"""
        np.random.seed(42)
        df = pd.DataFrame({
            'A': np.random.randn(50),
            'B': np.random.randn(50),
            'C': np.random.randn(50)
        })
        
        # Create correlation
        df['D'] = df['A'] * 2 + np.random.randn(50) * 0.1
        
        fig = create_heatmap(df, ['A', 'B', 'C', 'D'], method='pearson')
        
        assert fig is not None


class TestPlotIntegration:
    """Integration tests for visualization pipeline"""
    
    def test_multiple_plots_creation(self):
        """Test creating multiple plot types"""
        df = pd.DataFrame({
            'Numeric1': np.random.randn(100),
            'Numeric2': np.random.randn(100),
            'Numeric3': np.random.randn(100),
            'Category': np.random.choice(['A', 'B', 'C'], 100)
        })
        
        # Create various plots
        hist_fig = create_histogram(df, 'Numeric1')
        box_fig = create_box_plot(df, ['Numeric1', 'Numeric2'])
        scatter_fig = create_scatter_plot(df, 'Numeric1', 'Numeric2')
        heatmap_fig = create_heatmap(df, ['Numeric1', 'Numeric2', 'Numeric3'])
        
        # All should be created successfully
        assert all([
            hist_fig is not None,
            box_fig is not None,
            scatter_fig is not None,
            heatmap_fig is not None
        ])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])