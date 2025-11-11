"""
Validation utilities for DataFlow Lab
Input validation, data quality checks, and parameter validation
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional


def validate_file_type(filename: str) -> bool:
    """
    Validate if file type is supported
    
    Args:
        filename: Name of the file
        
    Returns:
        bool: True if file type is supported
    """
    allowed_extensions = ['.csv', '.xlsx', '.xls']
    file_extension = Path(filename).suffix.lower()
    return file_extension in allowed_extensions


def validate_file_size(size_bytes: int, max_size_mb: int = 200) -> bool:
    """
    Validate if file size is within limits
    
    Args:
        size_bytes: File size in bytes
        max_size_mb: Maximum allowed size in MB
        
    Returns:
        bool: True if file size is acceptable
    """
    max_size_bytes = max_size_mb * 1024 * 1024
    return size_bytes <= max_size_bytes


def validate_dataframe(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    issues = []
    
    
    if df.empty:
        issues.append("DataFrame is empty")
        return False, issues
    
    
    if df.columns.duplicated().any():
        dup_cols = df.columns[df.columns.duplicated()].tolist()
        issues.append(f"Duplicate column names found: {dup_cols}")
    
    
    empty_cols = df.columns[df.isnull().all()].tolist()
    if empty_cols:
        issues.append(f"Completely empty columns: {empty_cols}")
    
    if df.columns.is_unique:
        single_value_cols = []
        for col in df.columns:
            if df[col].nunique() == 1:
                single_value_cols.append(col)
        if single_value_cols:
            issues.append(f"Columns with only one unique value: {single_value_cols}")
    is_valid = len(issues) == 0
    return is_valid, issues


def validate_column_exists(df: pd.DataFrame, column: str) -> bool:
    """
    Check if column exists in DataFrame
    
    Args:
        df: pandas DataFrame
        column: Column name to check
        
    Returns:
        bool: True if column exists
    """
    return column in df.columns


def validate_numeric_column(df: pd.DataFrame, column: str) -> Tuple[bool, Optional[str]]:
    """
    Validate if column is numeric
    
    Args:
        df: pandas DataFrame
        column: Column name
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if column not in df.columns:
        return False, f"Column '{column}' not found"
    
    if not pd.api.types.is_numeric_dtype(df[column]):
        return False, f"Column '{column}' is not numeric"
    
    return True, None


def validate_categorical_column(df: pd.DataFrame, column: str) -> Tuple[bool, Optional[str]]:
    """
    Validate if column is categorical
    
    Args:
        df: pandas DataFrame
        column: Column name
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if column not in df.columns:
        return False, f"Column '{column}' not found"
    
    if pd.api.types.is_numeric_dtype(df[column]):
        return False, f"Column '{column}' is numeric, not categorical"
    
    return True, None


def validate_cleaning_method(method: str, column_type: str) -> Tuple[bool, Optional[str]]:
    """
    Validate if cleaning method is appropriate for column type
    
    Args:
        method: Cleaning method name
        column_type: Type of column (numeric, categorical)
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    numeric_methods = ['mean', 'median']
    categorical_methods = ['mode']
    universal_methods = ['forward_fill', 'backward_fill', 'drop']
    
    if column_type == 'numeric':
        valid_methods = numeric_methods + universal_methods
    elif column_type == 'categorical':
        valid_methods = categorical_methods + universal_methods
    else:
        return False, f"Unknown column type: {column_type}"
    
    if method not in valid_methods:
        return False, f"Method '{method}' not valid for {column_type} columns"
    
    return True, None


def validate_visualization_params(
    df: pd.DataFrame,
    plot_type: str,
    **kwargs
) -> Tuple[bool, Optional[str]]:
    """
    Validate parameters for visualization
    
    Args:
        df: pandas DataFrame
        plot_type: Type of plot
        **kwargs: Additional parameters
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if plot_type == 'scatter':
        x_col = kwargs.get('x_col')
        y_col = kwargs.get('y_col')
        
        if not x_col or not y_col:
            return False, "Scatter plot requires both x_col and y_col"
        
        if x_col not in df.columns:
            return False, f"Column '{x_col}' not found"
        
        if y_col not in df.columns:
            return False, f"Column '{y_col}' not found"
    
    elif plot_type == 'histogram':
        column = kwargs.get('column')
        
        if not column:
            return False, "Histogram requires column parameter"
        
        if column not in df.columns:
            return False, f"Column '{column}' not found"
        
        is_numeric, error = validate_numeric_column(df, column)
        if not is_numeric:
            return False, error
    
    elif plot_type == 'heatmap':
        columns = kwargs.get('columns', [])
        
        if len(columns) < 2:
            return False, "Heatmap requires at least 2 columns"
        
        for col in columns:
            if col not in df.columns:
                return False, f"Column '{col}' not found"
            
            is_numeric, error = validate_numeric_column(df, col)
            if not is_numeric:
                return False, f"Heatmap requires numeric columns. {error}"
    
    return True, None


def validate_export_format(format: str) -> bool:
    """
    Validate export format
    
    Args:
        format: Export format
        
    Returns:
        bool: True if format is supported
    """
    allowed_formats = ['csv', 'excel', 'xlsx', 'json', 'parquet']
    return format.lower() in allowed_formats


def validate_imputation_parameters(
    df: pd.DataFrame,
    columns: List[str],
    method: str
) -> Tuple[bool, Optional[str]]:
    """
    Validate parameters for missing value imputation
    
    Args:
        df: pandas DataFrame
        columns: List of column names
        method: Imputation method
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    # Check if columns exist
    for col in columns:
        if col not in df.columns:
            return False, f"Column '{col}' not found"
    
    # Check if columns have missing values
    missing_counts = df[columns].isnull().sum()
    if missing_counts.sum() == 0:
        return False, "Selected columns have no missing values"
    
    # Validate method for each column
    for col in columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            column_type = 'numeric'
        else:
            column_type = 'categorical'
        
        is_valid, error = validate_cleaning_method(method, column_type)
        if not is_valid:
            return False, f"Column '{col}': {error}"
    
    return True, None


def validate_outlier_parameters(
    df: pd.DataFrame,
    columns: List[str],
    method: str
) -> Tuple[bool, Optional[str]]:
    """
    Validate parameters for outlier detection
    
    Args:
        df: pandas DataFrame
        columns: List of column names
        method: Detection method ('IQR' or 'Z-Score')
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    allowed_methods = ['IQR', 'Z-Score']
    
    if method not in allowed_methods:
        return False, f"Method must be one of {allowed_methods}"
    
    # Check if columns exist and are numeric
    for col in columns:
        if col not in df.columns:
            return False, f"Column '{col}' not found"
        
        is_numeric, error = validate_numeric_column(df, col)
        if not is_numeric:
            return False, error
    
    return True, None


def validate_correlation_parameters(
    df: pd.DataFrame,
    columns: List[str],
    method: str
) -> Tuple[bool, Optional[str]]:
    """
    Validate parameters for correlation analysis
    
    Args:
        df: pandas DataFrame
        columns: List of column names
        method: Correlation method
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    allowed_methods = ['pearson', 'spearman', 'kendall']
    
    if method not in allowed_methods:
        return False, f"Method must be one of {allowed_methods}"
    
    if len(columns) < 2:
        return False, "Correlation requires at least 2 columns"
    
    # Check if columns exist and are numeric
    for col in columns:
        if col not in df.columns:
            return False, f"Column '{col}' not found"
        
        is_numeric, error = validate_numeric_column(df, col)
        if not is_numeric:
            return False, error
    
    return True, None


def validate_data_types_conversion(
    df: pd.DataFrame,
    column: str,
    target_type: str
) -> Tuple[bool, Optional[str]]:
    """
    Validate if data type conversion is possible
    
    Args:
        df: pandas DataFrame
        column: Column name
        target_type: Target data type
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    allowed_types = ['numeric', 'datetime', 'category', 'string']
    
    if target_type not in allowed_types:
        return False, f"Target type must be one of {allowed_types}"
    
    if column not in df.columns:
        return False, f"Column '{column}' not found"
    
    # Test conversion on sample
    try:
        sample = df[column].dropna().head(100)
        
        if target_type == 'numeric':
            pd.to_numeric(sample, errors='raise')
        elif target_type == 'datetime':
            pd.to_datetime(sample, errors='raise')
        elif target_type in ['category', 'string']:
            # These conversions are always safe
            pass
        
        return True, None
    
    except Exception as e:
        return False, f"Cannot convert '{column}' to {target_type}: {str(e)}"