"""
Helper utilities for DataFlow Lab
Common functions for data processing, analysis, and reporting
"""
import pandas as pd
import numpy as np
import base64
from pathlib import Path
from typing import Dict, List, Any, Optional
from scipy import stats


def get_base64_image(image_path: Path) -> Optional[str]:
    """
    Convert image to base64 string for embedding in HTML
    
    Args:
        image_path: Path to image file
        
    Returns:
        Base64 encoded string or None if file not found
    """
    try:
        if not image_path.exists():
            return None
        
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    except Exception as e:
        print(f"Error loading image: {e}")
        return None


def get_dataframe_info(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Get comprehensive information about DataFrame
    
    Args:
        df: pandas DataFrame
        
    Returns:
        Dictionary with DataFrame information
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    datetime_cols = df.select_dtypes(include=['datetime64']).columns
    boolean_cols = df.select_dtypes(include=['bool']).columns
    
    info = {
        'n_rows': len(df),
        'n_columns': len(df.columns),
        'n_numeric': len(numeric_cols),
        'n_categorical': len(categorical_cols),
        'n_datetime': len(datetime_cols),
        'n_boolean': len(boolean_cols),
        'total_missing': int(df.isnull().sum().sum()),
        'missing_percentage': round(df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100, 2) if len(df) * len(df.columns) > 0 else 0,
        'total_duplicates': int(df.duplicated().sum()),
        'duplicate_percentage': round(df.duplicated().sum() / len(df) * 100, 2) if len(df) > 0 else 0,
        'memory_usage_mb': round(df.memory_usage(deep=True).sum() / 1024**2, 2),
        'column_names': df.columns.tolist(),
        'dtypes': df.dtypes.astype(str).to_dict()
    }
    
    return info


def detect_outliers_iqr(series: pd.Series, multiplier: float = 1.5) -> pd.Series:
    """
    Detect outliers using IQR method
    
    Args:
        series: pandas Series
        multiplier: IQR multiplier (default 1.5)
        
    Returns:
        Boolean Series indicating outliers
    """
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    
    return (series < lower_bound) | (series > upper_bound)


def detect_outliers_zscore(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """
    Detect outliers using Z-score method
    
    Args:
        series: pandas Series
        threshold: Z-score threshold (default 3.0)
        
    Returns:
        Boolean Series indicating outliers
    """
    z_scores = np.abs(stats.zscore(series.dropna()))
    
    # Create boolean series with same index as original
    outliers = pd.Series(False, index=series.index)
    outliers.loc[series.dropna().index] = z_scores > threshold
    
    return outliers


def calculate_skewness(series: pd.Series) -> float:
    """
    Calculate skewness of a numeric series
    
    Args:
        series: pandas Series (numeric)
        
    Returns:
        Skewness value
    """
    return float(series.skew())


def calculate_kurtosis(series: pd.Series) -> float:
    """
    Calculate kurtosis of a numeric series
    
    Args:
        series: pandas Series (numeric)
        
    Returns:
        Kurtosis value
    """
    return float(series.kurtosis())


def identify_column_type(series: pd.Series) -> str:
    """
    Identify the most appropriate type for a column
    
    Args:
        series: pandas Series
        
    Returns:
        Suggested type as string
    """
    # Already numeric
    if pd.api.types.is_numeric_dtype(series):
        return 'numeric'
    
    # Check datetime
    if pd.api.types.is_datetime64_any_dtype(series):
        return 'datetime'
    
    # Check boolean
    if pd.api.types.is_bool_dtype(series):
        return 'boolean'
    
    # For object types, try to infer
    if series.dtype == 'object':
        # Try numeric conversion
        try:
            pd.to_numeric(series, errors='raise')
            return 'numeric_convertible'
        except:
            pass
        
        # Try datetime conversion
        try:
            pd.to_datetime(series, errors='raise')
            return 'datetime_convertible'
        except:
            pass
        
        # Check if categorical (low cardinality)
        if series.nunique() / len(series) < 0.5:
            return 'categorical'
        
        return 'text'
    
    return 'unknown'


def suggest_imputation_method(series: pd.Series) -> str:
    """
    Suggest best imputation method for a column
    
    Args:
        series: pandas Series with missing values
        
    Returns:
        Suggested imputation method
    """
    if not series.isnull().any():
        return 'none_needed'
    
    # For numeric columns
    if pd.api.types.is_numeric_dtype(series):
        skewness = abs(series.skew())
        
        # If highly skewed, use median
        if skewness > 1:
            return 'median'
        else:
            return 'mean'
    
    # For categorical/object columns
    else:
        return 'mode'


def format_number(num: float, decimals: int = 2) -> str:
    """
    Format number with thousands separator and decimals
    
    Args:
        num: Number to format
        decimals: Number of decimal places
        
    Returns:
        Formatted string
    """
    if pd.isna(num):
        return 'N/A'
    
    if abs(num) >= 1000000:
        return f"{num/1000000:.{decimals}f}M"
    elif abs(num) >= 1000:
        return f"{num/1000:.{decimals}f}K"
    else:
        return f"{num:.{decimals}f}"


def calculate_missing_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze patterns in missing data
    
    Args:
        df: pandas DataFrame
        
    Returns:
        DataFrame with missing data patterns
    """
    # Create binary matrix of missing values
    missing_matrix = df.isnull().astype(int)
    
    # Group by pattern and count
    pattern_counts = missing_matrix.groupby(list(missing_matrix.columns)).size().reset_index(name='count')
    pattern_counts = pattern_counts.sort_values('count', ascending=False)
    
    return pattern_counts


def get_column_statistics(df: pd.DataFrame, column: str) -> Dict[str, Any]:
    """
    Get comprehensive statistics for a column
    
    Args:
        df: pandas DataFrame
        column: Column name
        
    Returns:
        Dictionary with statistics
    """
    col_data = df[column]
    
    stats_dict = {
        'name': column,
        'dtype': str(col_data.dtype),
        'count': int(col_data.count()),
        'missing': int(col_data.isnull().sum()),
        'missing_pct': round(col_data.isnull().sum() / len(df) * 100, 2),
        'unique': int(col_data.nunique()),
        'unique_pct': round(col_data.nunique() / len(df) * 100, 2)
    }
    
    if pd.api.types.is_numeric_dtype(col_data):
        stats_dict.update({
            'mean': round(col_data.mean(), 4) if not col_data.empty else None,
            'median': round(col_data.median(), 4) if not col_data.empty else None,
            'std': round(col_data.std(), 4) if not col_data.empty else None,
            'min': round(col_data.min(), 4) if not col_data.empty else None,
            'max': round(col_data.max(), 4) if not col_data.empty else None,
            'q25': round(col_data.quantile(0.25), 4) if not col_data.empty else None,
            'q75': round(col_data.quantile(0.75), 4) if not col_data.empty else None,
            'skew': round(col_data.skew(), 4) if not col_data.empty else None,
            'kurtosis': round(col_data.kurtosis(), 4) if not col_data.empty else None
        })
        
        # Detect outliers
        outliers_iqr = detect_outliers_iqr(col_data)
        stats_dict['outliers'] = int(outliers_iqr.sum())
        stats_dict['outliers_pct'] = round(outliers_iqr.sum() / len(df) * 100, 2)
    
    else:
        # Categorical statistics
        mode_val = col_data.mode()
        stats_dict.update({
            'mode': str(mode_val[0]) if len(mode_val) > 0 else 'N/A',
            'mode_freq': int(col_data.value_counts().iloc[0]) if len(col_data.value_counts()) > 0 else 0,
            'mode_pct': round(col_data.value_counts().iloc[0] / len(df) * 100, 2) if len(col_data.value_counts()) > 0 else 0
        })
    
    return stats_dict


def create_summary_report(df_original: pd.DataFrame, df_cleaned: pd.DataFrame) -> Dict[str, Any]:
    """
    Create summary report comparing original and cleaned datasets
    
    Args:
        df_original: Original DataFrame
        df_cleaned: Cleaned DataFrame
        
    Returns:
        Dictionary with comparison metrics
    """
    report = {
        # Original stats
        'rows_original': len(df_original),
        'columns_original': len(df_original.columns),
        'missing_original': int(df_original.isnull().sum().sum()),
        'duplicates_original': int(df_original.duplicated().sum()),
        'memory_original_mb': round(df_original.memory_usage(deep=True).sum() / 1024**2, 2),
        
        # Cleaned stats
        'rows_cleaned': len(df_cleaned),
        'columns_cleaned': len(df_cleaned.columns),
        'missing_cleaned': int(df_cleaned.isnull().sum().sum()),
        'duplicates_cleaned': int(df_cleaned.duplicated().sum()),
        'memory_cleaned_mb': round(df_cleaned.memory_usage(deep=True).sum() / 1024**2, 2),
        
        # Changes
        'rows_removed': len(df_original) - len(df_cleaned),
        'missing_removed': int(df_original.isnull().sum().sum() - df_cleaned.isnull().sum().sum()),
        'duplicates_removed': int(df_original.duplicated().sum() - df_cleaned.duplicated().sum())
    }
    
    return report


def bin_numeric_column(series: pd.Series, n_bins: int = 10) -> pd.Series:
    """
    Bin a numeric column into categories
    
    Args:
        series: pandas Series (numeric)
        n_bins: Number of bins
        
    Returns:
        Series with binned categories
    """
    return pd.cut(series, bins=n_bins, duplicates='drop')


def normalize_column(series: pd.Series, method: str = 'minmax') -> pd.Series:
    """
    Normalize a numeric column
    
    Args:
        series: pandas Series (numeric)
        method: Normalization method ('minmax' or 'zscore')
        
    Returns:
        Normalized Series
    """
    if method == 'minmax':
        min_val = series.min()
        max_val = series.max()
        if max_val == min_val:
            return series
        return (series - min_val) / (max_val - min_val)
    
    elif method == 'zscore':
        mean_val = series.mean()
        std_val = series.std()
        if std_val == 0:
            return series
        return (series - mean_val) / std_val
    
    return series


def detect_data_types_issues(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Detect potential data type issues in DataFrame
    
    Args:
        df: pandas DataFrame
        
    Returns:
        List of issues found
    """
    issues = []
    
    for col in df.columns:
        col_type = df[col].dtype
        
        # Check object columns that could be numeric
        if col_type == 'object':
            try:
                numeric_series = pd.to_numeric(df[col], errors='coerce')
                non_null_pct = numeric_series.notna().sum() / len(df) * 100
                
                if non_null_pct > 80:  # If >80% can be converted
                    issues.append({
                        'column': col,
                        'current_type': str(col_type),
                        'suggested_type': 'numeric',
                        'reason': f'{non_null_pct:.1f}% of values can be converted to numeric'
                    })
            except:
                pass
            
            # Check if could be datetime
            try:
                datetime_series = pd.to_datetime(df[col], errors='coerce')
                non_null_pct = datetime_series.notna().sum() / len(df) * 100
                
                if non_null_pct > 80:
                    issues.append({
                        'column': col,
                        'current_type': str(col_type),
                        'suggested_type': 'datetime',
                        'reason': f'{non_null_pct:.1f}% of values can be converted to datetime'
                    })
            except:
                pass
    
    return issues


def calculate_correlation_strength(corr_value: float) -> str:
    """
    Classify correlation strength
    
    Args:
        corr_value: Correlation coefficient
        
    Returns:
        Strength description
    """
    abs_corr = abs(corr_value)
    
    if abs_corr >= 0.9:
        return "Very Strong"
    elif abs_corr >= 0.7:
        return "Strong"
    elif abs_corr >= 0.5:
        return "Moderate"
    elif abs_corr >= 0.3:
        return "Weak"
    else:
        return "Very Weak"


def get_memory_usage_by_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Get memory usage breakdown by column
    
    Args:
        df: pandas DataFrame
        
    Returns:
        DataFrame with memory usage per column
    """
    memory_usage = df.memory_usage(deep=True)
    memory_df = pd.DataFrame({
        'Column': memory_usage.index,
        'Memory (MB)': (memory_usage.values / (1024**2)).round(2),
        'Memory (%)': (memory_usage.values / memory_usage.sum() * 100).round(2)
    })
    
    return memory_df.sort_values('Memory (MB)', ascending=False)


def sample_dataframe(df: pd.DataFrame, n: int = 1000, random_state: int = 42) -> pd.DataFrame:
    """
    Sample DataFrame for large datasets
    
    Args:
        df: pandas DataFrame
        n: Number of samples
        random_state: Random seed
        
    Returns:
        Sampled DataFrame
    """
    if len(df) <= n:
        return df
    
    return df.sample(n=n, random_state=random_state)


def calculate_data_quality_score(df: pd.DataFrame) -> float:
    """
    Calculate overall data quality score (0-100)
    
    Args:
        df: pandas DataFrame
        
    Returns:
        Data quality score
    """
    # Components of quality score
    total_cells = len(df) * len(df.columns)
    if total_cells == 0:
        return 100.0
    
    completeness = 1 - (df.isnull().sum().sum() / total_cells)
    uniqueness = 1 - (df.duplicated().sum() / len(df)) if len(df) > 0 else 1
    
    # Validity (check for obvious issues)
    validity_issues = 0
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            # Check for extreme outliers (beyond 5 std)
            if df[col].std() > 0:
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                validity_issues += (z_scores > 5).sum()
    
    validity = 1 - (validity_issues / total_cells)
    validity = max(0, validity)  # Ensure non-negative
    
    # Weighted average
    quality_score = (
        completeness * 0.4 +
        uniqueness * 0.3 +
        validity * 0.3
    ) * 100
    
    return round(quality_score, 2)


def generate_cleaning_recommendations(df: pd.DataFrame) -> List[Dict[str, str]]:
    """
    Generate automated cleaning recommendations
    
    Args:
        df: pandas DataFrame
        
    Returns:
        List of recommendation dictionaries
    """
    recommendations = []
    
    # Check for missing values
    missing_cols = df.columns[df.isnull().any()].tolist()
    if missing_cols:
        for col in missing_cols[:5]:  # Top 5
            missing_pct = df[col].isnull().sum() / len(df) * 100
            strategy = suggest_imputation_method(df[col])
            recommendations.append({
                'issue': 'Missing Values',
                'column': col,
                'recommendation': f"Use {strategy} imputation ({missing_pct:.1f}% missing)",
                'priority': 'High' if missing_pct > 30 else 'Medium'
            })
    
    # Check for duplicates
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        dup_pct = dup_count / len(df) * 100
        recommendations.append({
            'issue': 'Duplicate Rows',
            'column': 'All',
            'recommendation': f"Remove {dup_count} duplicate rows ({dup_pct:.1f}%)",
            'priority': 'High' if dup_pct > 10 else 'Medium'
        })
    
    # Check for outliers
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols[:5]:  # Top 5
        outliers = detect_outliers_iqr(df[col])
        if outliers.sum() > 0:
            outlier_pct = outliers.sum() / len(df) * 100
            recommendations.append({
                'issue': 'Outliers',
                'column': col,
                'recommendation': f"Review {outliers.sum()} outliers ({outlier_pct:.1f}%) - IQR method",
                'priority': 'Low'
            })
    
    return recommendations
def get_missing_value_pattern(df: pd.DataFrame) -> pd.DataFrame:
    """
    Alias for calculate_missing_patterns for backward compatibility
    
    Args:
        df: pandas DataFrame
        
    Returns:
        DataFrame with missing data patterns
    """
    return calculate_missing_patterns(df)