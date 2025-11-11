"""
Data cleaning module with various cleaning operations
"""
import pandas as pd
import numpy as np
import streamlit as st
from typing import List, Dict, Optional
import sys 
from pathlib import Path
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
    
       
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.helpers import detect_outliers_iqr, detect_outliers_zscore


def handle_missing_values(
    df: pd.DataFrame, 
    columns: List[str], 
    method: str = "mean"
) -> pd.DataFrame:
    """
    Handle missing values using specified method
    
    Args:
        df: pandas DataFrame
        columns: List of column names to process
        method: Imputation method (mean, median, mode, forward_fill, backward_fill, drop)
        
    Returns:
        Cleaned DataFrame
    """
    df_clean = df.copy()
    
    for col in columns:
        if method == "mean":
            if pd.api.types.is_numeric_dtype(df_clean[col]):
                df_clean[col].fillna(df_clean[col].mean(), inplace=True)
        elif method == "median":
            if pd.api.types.is_numeric_dtype(df_clean[col]):
                df_clean[col].fillna(df_clean[col].median(), inplace=True)
        elif method == "mode":
            mode_val = df_clean[col].mode()
            if len(mode_val) > 0:
                df_clean[col].fillna(mode_val[0], inplace=True)
        elif method == "forward_fill":
            df_clean[col].fillna(method='ffill', inplace=True)
        elif method == "backward_fill":
            df_clean[col].fillna(method='bfill', inplace=True)
        elif method == "drop":
            df_clean = df_clean.dropna(subset=[col])
    
    return df_clean


def remove_duplicates(
    df: pd.DataFrame, 
    strategy: str = "keep_first",
    subset: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Remove duplicate rows
    
    Args:
        df: pandas DataFrame
        strategy: keep_first, keep_last, or remove_all
        subset: Columns to consider for duplicates
        
    Returns:
        Cleaned DataFrame
    """
    df_clean = df.copy()
    
    if strategy == "keep_first":
        df_clean = df_clean.drop_duplicates(subset=subset, keep='first')
    elif strategy == "keep_last":
        df_clean = df_clean.drop_duplicates(subset=subset, keep='last')
    elif strategy == "remove_all":
        df_clean = df_clean.drop_duplicates(subset=subset, keep=False)
    
    return df_clean


def convert_data_types(
    df: pd.DataFrame, 
    conversions: Dict[str, str]
) -> pd.DataFrame:
    """
    Convert column data types
    
    Args:
        df: pandas DataFrame
        conversions: Dictionary mapping column names to target types
        
    Returns:
        DataFrame with converted types
    """
    df_clean = df.copy()
    
    for col, target_type in conversions.items():
        try:
            if target_type == "numeric":
                df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
            elif target_type == "datetime":
                df_clean[col] = pd.to_datetime(df_clean[col], errors='coerce')
            elif target_type == "category":
                df_clean[col] = df_clean[col].astype('category')
            elif target_type == "string":
                df_clean[col] = df_clean[col].astype(str)
        except Exception as e:
            st.warning(f"Could not convert {col} to {target_type}: {str(e)}")
    
    return df_clean


def handle_outliers(
    df: pd.DataFrame,
    columns: List[str],
    method: str = "IQR",
    action: str = "flag"
) -> pd.DataFrame:
    """
    Handle outliers in numeric columns
    
    Args:
        df: pandas DataFrame
        columns: List of numeric column names
        method: Detection method (IQR or Z-Score)
        action: Action to take (flag, remove, or cap)
        
    Returns:
        DataFrame with outliers handled
    """
    df_clean = df.copy()
    
    for col in columns:
        if not pd.api.types.is_numeric_dtype(df_clean[col]):
            continue
        
        if method == "IQR":
            outlier_mask = detect_outliers_iqr(df_clean[col])
        else:
            outlier_mask = detect_outliers_zscore(df_clean[col])
        
        if action == "flag":
            df_clean[f'{col}_outlier'] = outlier_mask
        elif action == "remove":
            df_clean = df_clean[~outlier_mask]
        elif action == "cap":
            Q1 = df_clean[col].quantile(0.25)
            Q3 = df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            df_clean[col] = df_clean[col].clip(lower=lower_bound, upper=upper_bound)
    
    return df_clean


def render_cleaning_section(df: pd.DataFrame) -> pd.DataFrame:
    """
    Render the data cleaning section in Streamlit
    
    Args:
        df: pandas DataFrame to clean
        
    Returns:
        Cleaned DataFrame
    """
    st.markdown("### 🧹 Data Cleaning Workflow")
    st.markdown(f"**Current Dataset:** `{st.session_state.get('filename', 'Unnamed')}`")
    
    df_cleaned = df.copy()
    
    # Missing Values Section
    st.markdown("---")
    render_missing_values_cleaning(df_cleaned)
    
    # Duplicates Section
    st.markdown("---")
    df_cleaned = render_duplicates_cleaning(df_cleaned)
    
    # Data Types Section
    st.markdown("---")
    df_cleaned = render_data_types_cleaning(df_cleaned)
    
    # Outliers Section
    st.markdown("---")
    df_cleaned = render_outliers_cleaning(df_cleaned)
    
    return df_cleaned


def render_missing_values_cleaning(df: pd.DataFrame):
    """Render missing values cleaning interface"""
    st.markdown("#### 🔧 Handle Missing Values")
    
    missing_cols = df.columns[df.isnull().any()].tolist()
    
    if not missing_cols:
        st.success("✅ No missing values to handle!")
        return df
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        selected_cols = st.multiselect(
            "Select Columns",
            missing_cols,
            default=missing_cols[:min(3, len(missing_cols))],
            help="Choose columns to handle missing values"
        )
    
    with col2:
        imputation_method = st.selectbox(
            "Imputation Method",
            ["mean", "median", "mode", "forward_fill", "backward_fill", "drop", "MICE"],  # Added MICE
            help="Select method to handle missing values"
        )
    
    # Show MICE parameters if selected
    max_iter = 10
    if imputation_method == "MICE":
        st.info("🧠 MICE (Multivariate Imputation by Chained Equations) uses machine learning to predict missing values based on other columns.")
        max_iter = st.slider(
            "Max Iterations",
            min_value=5,
            max_value=50,
            value=10,
            help="Number of imputation rounds",
            key="mice_iterations"
        )
    
    if st.button("Apply Imputation", key="apply_missing", type="primary"):
        if selected_cols:
            missing_before = df[selected_cols].isnull().sum().sum()
            
            # Apply imputation based on method
            if imputation_method == "MICE":
                df_imputed = handle_mice_imputation(df, selected_cols, max_iter=max_iter)
            else:
                df_imputed = handle_missing_values(df, selected_cols, imputation_method)
            
            missing_after = df_imputed[selected_cols].isnull().sum().sum()
            
            st.session_state['df_cleaned'] = df_imputed
            
            # Display results
            st.success(f"✅ Successfully handled missing values using {imputation_method}!")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Missing Before", missing_before)
            with col2:
                st.metric("Missing After", missing_after)
            with col3:
                st.metric("Values Imputed", missing_before - missing_after)
            
            # Summary table
            summary_data = []
            for col in selected_cols:
                summary_data.append({
                    "Column": col,
                    "Before": int(df[col].isnull().sum()),
                    "After": int(df_imputed[col].isnull().sum())
                })
            
            summary_df = pd.DataFrame(summary_data)
            st.dataframe(summary_df, hide_index=True, use_container_width=True)
            
def render_duplicates_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """Render duplicates cleaning interface"""
    st.markdown("#### 🔁 Identify & Remove Duplicates")
    
    duplicate_count = df.duplicated().sum()
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.info(f"Found {duplicate_count} duplicate rows ({(duplicate_count/len(df)*100):.2f}%)")
    
    with col2:
        if duplicate_count > 0:
            strategy = st.selectbox(
                "Strategy",
                ["keep_first", "keep_last", "remove_all"],
                help="Choose how to handle duplicates"
            )
    
    if duplicate_count > 0 and st.button("Remove Duplicates", key="remove_dupes", type="primary"):
        df_cleaned = remove_duplicates(df, strategy)
        removed_count = len(df) - len(df_cleaned)
        
        st.session_state['df_cleaned'] = df_cleaned
        st.success(f"✅ Removed {removed_count} duplicate rows!")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Original Rows", len(df))
        with col2:
            st.metric("After Cleaning", len(df_cleaned))
        
        return df_cleaned
    
    return df


def render_data_types_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """Render data types cleaning interface"""
    st.markdown("#### 📊 Correct Data Types & Outliers")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Convert Data Types**")
        columns_to_convert = st.multiselect(
            "Select Columns to Convert",
            df.columns.tolist(),
            help="Choose columns to convert"
        )
        
        if columns_to_convert:
            target_type = st.selectbox(
                "Target Type",
                ["numeric", "datetime", "category", "string"]
            )
            
            if st.button("Convert Types", key="convert_types", type="primary"):
                conversions = {col: target_type for col in columns_to_convert}
                df_converted = convert_data_types(df, conversions)
                
                st.session_state['df_cleaned'] = df_converted
                st.success(f"✅ Converted {len(columns_to_convert)} columns to {target_type}!")
                
                return df_converted
    
    return df


def render_outliers_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """Render outliers cleaning interface"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if not numeric_cols:
        st.info("No numeric columns for outlier detection")
        return df
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        selected_cols = st.multiselect(
            "Select Numeric Columns",
            numeric_cols,
            default=numeric_cols[:min(2, len(numeric_cols))]
        )
    
    with col2:
        method = st.selectbox("Detection Method", ["IQR", "Z-Score"])
    
    with col3:
        action = st.selectbox("Action", ["flag", "remove", "cap"])
    
    if st.button("Handle Outliers", key="handle_outliers", type="primary"):
        if selected_cols:
            df_cleaned = handle_outliers(df, selected_cols, method, action)
            
            st.session_state['df_cleaned'] = df_cleaned
            st.success(f"✅ Outliers handled using {method} method!")
            
            return df_cleaned
    
    return df

def handle_mice_imputation(df: pd.DataFrame, columns: List[str], max_iter: int = 10, random_state: int = 42) -> pd.DataFrame:
    """
    Handle missing values using MICE (Multivariate Imputation by Chained Equations)
    
    Args:
        df: Input DataFrame
        columns: Columns to impute
        max_iter: Maximum number of imputation iterations
        random_state: Random state for reproducibility
    
    Returns:
        DataFrame with imputed values
    """
    df_imputed = df.copy()
    
    # Select only numeric columns for MICE
    numeric_cols = df[columns].select_dtypes(include=[np.number]).columns.tolist()
    
    if not numeric_cols:
        st.warning("MICE imputation requires numeric columns. No imputation performed.")
        return df_imputed
    
    # Initialize MICE imputer
    imputer = IterativeImputer(
        max_iter=max_iter,
        random_state=random_state,
        verbose=0
    )
    
    # Fit and transform
    try:
        imputed_values = imputer.fit_transform(df_imputed[numeric_cols])
        df_imputed[numeric_cols] = imputed_values
        st.success(f"✅ MICE imputation completed for {len(numeric_cols)} columns")
    except Exception as e:
        st.error(f"Error during MICE imputation: {str(e)}")
    
    return df_imputed