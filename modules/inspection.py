"""
Data inspection module with comprehensive EDA capabilities
"""
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
from scipy import stats
from typing import List, Optional
import sys
from pathlib import Path
import seaborn as sns

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.helpers import detect_outliers_iqr, detect_outliers_zscore


def get_basic_info(df: pd.DataFrame) -> dict:
    """Get basic DataFrame information"""
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "memory_usage": df.memory_usage(deep=True).sum() / (1024 * 1024),  # MB
        "missing_cells": df.isnull().sum().sum(),
        "missing_percentage": (df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100),
        "duplicates": df.duplicated().sum(),
        "numeric_cols": len(df.select_dtypes(include=[np.number]).columns),
        "categorical_cols": len(df.select_dtypes(include=['object', 'category']).columns),
        "datetime_cols": len(df.select_dtypes(include=['datetime64']).columns)
    }


def get_column_statistics(df: pd.DataFrame, column: str) -> dict:
    """Get detailed statistics for a column"""
    col_data = df[column]
    
    stats_dict = {
        "dtype": str(col_data.dtype),
        "non_null": col_data.count(),
        "null": col_data.isnull().sum(),
        "null_percentage": (col_data.isnull().sum() / len(col_data) * 100),
        "unique": col_data.nunique(),
        "unique_percentage": (col_data.nunique() / len(col_data) * 100)
    }
    
    # Numeric statistics
    if pd.api.types.is_numeric_dtype(col_data):
        stats_dict.update({
            "mean": col_data.mean(),
            "median": col_data.median(),
            "mode": col_data.mode()[0] if len(col_data.mode()) > 0 else None,
            "std": col_data.std(),
            "min": col_data.min(),
            "max": col_data.max(),
            "q25": col_data.quantile(0.25),
            "q75": col_data.quantile(0.75),
            "skewness": col_data.skew(),
            "kurtosis": col_data.kurtosis()
        })
    
    # Categorical statistics
    elif pd.api.types.is_string_dtype(col_data) or pd.api.types.is_categorical_dtype(col_data):
        value_counts = col_data.value_counts()
        stats_dict.update({
            "most_common": value_counts.index[0] if len(value_counts) > 0 else None,
            "most_common_freq": value_counts.iloc[0] if len(value_counts) > 0 else 0,
            "least_common": value_counts.index[-1] if len(value_counts) > 0 else None,
            "least_common_freq": value_counts.iloc[-1] if len(value_counts) > 0 else 0
        })
    
    return stats_dict


def visualize_missing_patterns(df: pd.DataFrame):
    """Visualize missing data patterns using heatmap only"""
    st.markdown("#### 🔍 Missing Data Patterns")
    
    missing_count = df.isnull().sum().sum()
    
    if missing_count == 0:
        st.success("✅ No missing data detected in the dataset!")
        return
    
    st.warning(f"⚠️ Found {missing_count:,} missing values across the dataset")
    
    # Show missing data summary
    missing_df = pd.DataFrame({
        'Column': df.columns,
        'Missing Count': df.isnull().sum().values,
        'Missing %': (df.isnull().sum().values / len(df) * 100).round(2)
    })
    missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing %', ascending=False)
    
    if len(missing_df) > 0:
        # Top section: Table and Bar chart side by side (organized by Missing %)
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown("**Missing Values Summary**")
            st.dataframe(missing_df, use_container_width=True, hide_index=True)
        
        with col2:
            st.markdown("**Missing Percentage by Variable**")
            # Bar chart showing missing percentages
            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(
                y=missing_df['Column'],
                x=missing_df['Missing %'],
                orientation='h',
                marker=dict(color='coral'),
                text=missing_df['Missing %'].round(1).astype(str) + '%',
                textposition='auto'
            ))
            fig_bar.update_layout(
                xaxis_title="Percentage Missing (%)",
                yaxis_title="Variable",
                height=max(300, len(missing_df) * 35),
                showlegend=False,
                yaxis=dict(autorange="reversed"),
                margin=dict(l=10, r=10, t=10, b=40)
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        
        # Create heatmap visualization (similar to your image)
        st.markdown("---")
        st.markdown("**Missing Data Pattern**")
        
        try:
            # Create binary missing data matrix (1 = missing, 0 = present)
            missing_matrix = df.isnull().astype(int)
            
            # Calculate optimal figure size based on data dimensions
            n_rows = len(df)
            n_cols = len(df.columns)
            
            # Dynamic width based on number of samples
            fig_width = max(12, min(20, n_rows / 50))
            fig_height = max(4, min(12, n_cols * 0.4))
            
            # Use matplotlib/seaborn for heatmap (similar to missingno style)
            fig, ax = plt.subplots(figsize=(fig_width, fig_height))
            
            # Create heatmap with x-axis showing sample indices
            sns.heatmap(
                missing_matrix.T,
                cmap=['#FFF9C4', '#8B0000'],  # Yellow (present) to Dark Red (missing)
                cbar_kws={'label': 'Missing (1) vs Present (0)'},
                ax=ax,
                yticklabels=df.columns,
                xticklabels=False  # We'll add custom x-axis labels
            )
            
            # Add custom x-axis with sample indices
            ax.set_title('Missing Data Pattern', fontsize=14, fontweight='bold', pad=20)
            ax.set_xlabel('Patient Index', fontsize=11)
            ax.set_ylabel('', fontsize=11)
            
            # Add x-axis tick marks at intervals
            n_samples = len(df)
            if n_samples <= 50:
                tick_interval = 5
            elif n_samples <= 200:
                tick_interval = 20
            elif n_samples <= 500:
                tick_interval = 50
            else:
                tick_interval = 100
            
            tick_positions = list(range(0, n_samples, tick_interval))
            if n_samples - 1 not in tick_positions:
                tick_positions.append(n_samples - 1)
            
            ax.set_xticks(tick_positions)
            ax.set_xticklabels(tick_positions, rotation=0, fontsize=9)
            
            # Add grid lines for better readability
            ax.set_xticks(range(0, n_samples, tick_interval), minor=True)
            ax.grid(which='minor', axis='x', linestyle=':', alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            
            st.caption("📊 Dark red indicates missing data. Yellow indicates present data. This shows the pattern of missingness across rows.")
            
        except Exception as e:
            st.error(f"❌ Error creating visualization: {str(e)}")
            import traceback
            with st.expander("View Error Details"):
                st.code(traceback.format_exc())


def explain_distribution_shape(df: pd.DataFrame, column: str):
    """
    Provide interpretation of distribution characteristics
    """
    data = df[column].dropna()
    
    if len(data) < 3:
        st.warning("Not enough data points for distribution analysis")
        return
    
    # Calculate statistics
    skewness = stats.skew(data)
    kurtosis = stats.kurtosis(data)
    
    # Normality test (only if enough data)
    if len(data) >= 8:
        _, normality_p = stats.normaltest(data)
    else:
        normality_p = None
    
    st.markdown("#### 📊 Distribution Interpretation")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Skewness", f"{skewness:.3f}")
        if abs(skewness) < 0.5:
            st.caption("✅ **Symmetric**")
            st.caption("Data is balanced around center")
        elif skewness > 0:
            st.caption("➡️ **Right-skewed**")
            st.caption("Tail extends to the right")
        else:
            st.caption("⬅️ **Left-skewed**")
            st.caption("Tail extends to the left")
    
    with col2:
        st.metric("Kurtosis", f"{kurtosis:.3f}")
        if abs(kurtosis) < 0.5:
            st.caption("📊 **Mesokurtic**")
            st.caption("Normal-like tails")
        elif kurtosis > 0:
            st.caption("📈 **Leptokurtic**")
            st.caption("Heavy tails, peaked center")
        else:
            st.caption("📉 **Platykurtic**")
            st.caption("Light tails, flat center")
    
    with col3:
        if normality_p is not None:
            st.metric("Normality p-value", f"{normality_p:.4f}")
            if normality_p > 0.05:
                st.caption("✅ **Possibly Normal**")
                st.caption("Passes normality test")
            else:
                st.caption("❌ **Not Normal**")
                st.caption("Fails normality test")
        else:
            st.metric("Normality Test", "N/A")
            st.caption("Need more data (≥8)")
    
    # Detailed explanation
    st.markdown("---")
    st.markdown("**📚 Understanding Your Distribution:**")
    
    # Case 1: Symmetric but NOT Normal
    if abs(skewness) < 0.5 and normality_p is not None and normality_p < 0.05:
        st.info("""
        **⚠️ Symmetric but NOT Normal!**
        
        Your data is symmetric (balanced around the center) but fails the normality test. 
        This could mean:
        
        - **Uniform distribution**: Values are evenly spread (flat histogram)
        - **Bimodal distribution**: Two distinct peaks in your data
        - **Heavy tails**: More extreme values than a normal distribution would have
        - **Light tails**: Fewer extreme values than expected in a normal distribution
        - **Plateaus**: Flat regions in the distribution
        
        💡 **Important**: Being symmetric is good for many analyses, but some statistical tests 
        require true normality. Consider using:
        - Non-parametric tests (Mann-Whitney U, Kruskal-Wallis)
        - Robust statistics (median, IQR)
        - Transformations if appropriate
        
        **Key Point**: Symmetry ≠ Normality. A distribution can look balanced but still 
        have different characteristics than a bell curve!
        """)
    
    # Case 2: Symmetric AND Normal
    elif abs(skewness) < 0.5 and normality_p is not None and normality_p > 0.05:
        st.success("""
        **✅ Symmetric AND Normal!**
        
        Your data follows a normal (Gaussian) distribution. This means:
        
        - ✅ Mean ≈ Median ≈ Mode (all measures of center are similar)
        - ✅ 68% of data within 1 standard deviation of mean
        - ✅ 95% of data within 2 standard deviations of mean
        - ✅ 99.7% of data within 3 standard deviations of mean
        - ✅ Suitable for parametric statistical tests (t-tests, ANOVA, linear regression)
        - ✅ Many statistical assumptions are met
        
        💡 **Best practices**:
        - Use mean and standard deviation to describe the data
        - Parametric tests are appropriate
        - Confidence intervals are reliable
        """)
    
    # Case 3: Skewed Distribution
    elif abs(skewness) >= 0.5:
        direction = "right" if skewness > 0 else "left"
        tail_side = "high" if skewness > 0 else "low"
        
        st.warning(f"""
        **⚠️ Skewed Distribution ({direction}-skewed)**
        
        Your data is NOT symmetric. The tail extends to the {direction}.
        
        **Characteristics:**
        {'- Mean > Median (pulled by high values)' if skewness > 0 else '- Mean < Median (pulled by low values)'}
        - Distribution is asymmetric
        - Presence of {tail_side} outliers or extreme values
        - NOT suitable for tests assuming normality
        
        **Recommendations:**
        
        1. **Use robust statistics:**
           - Median instead of mean for central tendency
           - IQR instead of standard deviation for spread
        
        2. **Consider transformations:**
           {'- Log transformation (for right skew)' if skewness > 0 else '- Square or exponential transformation (for left skew)'}
           - Square root transformation
           - Box-Cox transformation
        
        3. **Use appropriate tests:**
           - Non-parametric tests (Wilcoxon, Mann-Whitney)
           - Bootstrap methods
           - Robust regression techniques
        
        4. **Investigate the cause:**
           - Are there outliers that should be handled?
           - Is this the natural distribution of your data?
           - Are there different subgroups in your data?
        """)
    
    # Case 4: Insufficient data for normality test
    else:
        st.info("""
        **ℹ️ Limited Data for Full Analysis**
        
        Your dataset has fewer than 8 observations, which limits statistical testing.
        
        Based on skewness alone:
        - The distribution appears symmetric
        - However, we cannot perform a reliable normality test
        
        💡 **Recommendation**: Collect more data if possible for robust statistical analysis.
        """)
    
    # Visual guide
    with st.expander("📖 Visual Guide: Distribution Shapes"):
        st.markdown("""
        **Common Distribution Shapes:**
        
        1. **Normal (Bell Curve)**
           - Symmetric ✓
           - Single peak at center
           - Tails taper off smoothly
           - Skewness ≈ 0, Kurtosis ≈ 0
        
        2. **Uniform**
           - Symmetric ✓
           - Flat (all values equally likely)
           - No distinct peak
           - Skewness ≈ 0, Kurtosis < 0
        
        3. **Bimodal**
           - Can be symmetric ✓
           - Two distinct peaks
           - Suggests two subgroups
           - Skewness ≈ 0, Kurtosis can vary
        
        4. **Right-Skewed (Positive Skew)**
           - NOT symmetric ✗
           - Long right tail
           - Mean > Median
           - Common in: income, house prices, population
        
        5. **Left-Skewed (Negative Skew)**
           - NOT symmetric ✗
           - Long left tail
           - Mean < Median
           - Common in: test scores (when most do well), age at death
        
        6. **Leptokurtic (Heavy Tails)**
           - Can be symmetric ✓
           - More extreme values than normal
           - Peaked center
           - Higher risk of outliers
        
        7. **Platykurtic (Light Tails)**
           - Can be symmetric ✓
           - Fewer extreme values than normal
           - Flatter center
           - More uniform-like
        """)


def render_basic_info(df: pd.DataFrame):
    """Render basic dataset information"""
    st.markdown("#### 📋 Dataset Overview")
    
    info = get_basic_info(df)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("📊 Rows", f"{info['rows']:,}")
        st.metric("📝 Columns", f"{info['columns']}")
    
    with col2:
        st.metric("💾 Memory", f"{info['memory_usage']:.2f} MB")
        st.metric("🔢 Numeric Cols", f"{info['numeric_cols']}")
    
    with col3:
        st.metric("❓ Missing Cells", f"{info['missing_cells']:,}")
        st.metric("📄 Categorical Cols", f"{info['categorical_cols']}")
    
    with col4:
        st.metric("📉 Missing %", f"{info['missing_percentage']:.2f}%")
        st.metric("🔁 Duplicates", f"{info['duplicates']:,}")


def render_data_preview(df: pd.DataFrame):
    """Render data preview section"""
    st.markdown("#### 👀 Data Preview")
    
    preview_option = st.radio(
        "Select Preview Type",
        ["First Rows", "Last Rows", "Random Sample"],
        horizontal=True,
        key="preview_type"
    )
    
    n_rows = st.slider("Number of rows to display", 5, 50, 10, key="preview_rows")
    
    if preview_option == "First Rows":
        st.dataframe(df.head(n_rows), use_container_width=True)
    elif preview_option == "Last Rows":
        st.dataframe(df.tail(n_rows), use_container_width=True)
    else:
        st.dataframe(df.sample(n=min(n_rows, len(df))), use_container_width=True)


def render_column_details(df: pd.DataFrame):
    """Render detailed column information in tabular format"""
    st.markdown("#### 🔎 Column Details")
    
    selected_column = st.selectbox(
        "Select Column to Inspect",
        df.columns.tolist(),
        key="inspect_column"
    )
    
    if selected_column:
        stats = get_column_statistics(df, selected_column)
        
        # Create two columns layout
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown(f"**Column Information**")
            
            # Basic information table
            basic_info = pd.DataFrame({
                'Property': ['Column Name', 'Data Type', 'Non-Null Count', 'Null Count', 'Missing %', 'Unique Values', 'Unique %'],
                'Value': [
                    selected_column,
                    stats['dtype'],
                    f"{stats['non_null']:,}",
                    f"{stats['null']:,}",
                    f"{stats['null_percentage']:.2f}%",
                    f"{stats['unique']:,}",
                    f"{stats['unique_percentage']:.2f}%"
                ]
            })
            st.dataframe(basic_info, use_container_width=True, hide_index=True)
            
            # Numeric statistics table
            if pd.api.types.is_numeric_dtype(df[selected_column]):
                st.markdown("---")
                st.markdown("**Statistical Summary**")
                
                numeric_stats = pd.DataFrame({
                    'Statistic': ['Mean', 'Median', 'Mode', 'Std Dev', 'Variance', 'Min', 'Q1 (25%)', 'Q2 (50%)', 'Q3 (75%)', 'Max', 'Skewness', 'Kurtosis'],
                    'Value': [
                        f"{stats['mean']:.4f}",
                        f"{stats['median']:.4f}",
                        f"{stats['mode']:.4f}" if stats['mode'] is not None else 'N/A',
                        f"{stats['std']:.4f}",
                        f"{df[selected_column].var():.4f}",
                        f"{stats['min']:.4f}",
                        f"{stats['q25']:.4f}",
                        f"{stats['median']:.4f}",
                        f"{stats['q75']:.4f}",
                        f"{stats['max']:.4f}",
                        f"{stats['skewness']:.4f}",
                        f"{stats['kurtosis']:.4f}"
                    ]
                })
                st.dataframe(numeric_stats, use_container_width=True, hide_index=True)
            
            # Categorical statistics table
            elif pd.api.types.is_string_dtype(df[selected_column]) or pd.api.types.is_categorical_dtype(df[selected_column]):
                st.markdown("---")
                st.markdown("**Categorical Summary**")
                
                if stats['most_common']:
                    cat_stats = pd.DataFrame({
                        'Statistic': ['Most Common Value', 'Most Common Frequency', 'Least Common Value', 'Least Common Frequency'],
                        'Value': [
                            str(stats['most_common']),
                            f"{stats['most_common_freq']:,}",
                            str(stats['least_common']),
                            f"{stats['least_common_freq']:,}"
                        ]
                    })
                    st.dataframe(cat_stats, use_container_width=True, hide_index=True)
        
        with col2:
            # Visualization section
            if pd.api.types.is_numeric_dtype(df[selected_column]):
                st.markdown("**Distribution Visualization**")
                
                # Choose visualization style
                viz_style = st.radio(
                    "Visualization Style",
                    ["Histogram (Plotly)", "Histogram + KDE (Seaborn)"],
                    horizontal=True,
                    key=f"viz_style_{selected_column}"
                )
                
                if viz_style == "Histogram (Plotly)":
                    # Plotly histogram with clear outlines
                    fig = px.histogram(
                        df,
                        x=selected_column,
                        nbins=30,
                        title=f"Distribution of {selected_column}",
                        color_discrete_sequence=['#1f77b4']
                    )
                    
                    # Add clear bar outlines to prevent cloudiness
                    fig.update_traces(
                        marker=dict(
                            line=dict(
                                color='rgba(0, 0, 0, 0.6)',  # Dark outline
                                width=1.5  # Outline width
                            )
                        )
                    )
                    
                    fig.update_layout(
                        height=400, 
                        showlegend=False,
                        bargap=0.05  # Small gap between bars
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                
                else:
                    # Seaborn histogram with KDE
                    fig, ax = plt.subplots(figsize=(10, 4))
                    
                    sns.histplot(
                        data=df, 
                        x=selected_column, 
                        bins=30, 
                        kde=True,  # Add KDE line
                        color='#1f77b4',
                        edgecolor='black',  # Black outline
                        linewidth=1.2,
                        alpha=0.7,
                        ax=ax
                    )
                    
                    ax.set_title(f"Distribution of {selected_column}", fontsize=12, fontweight='bold')
                    ax.set_xlabel(selected_column, fontsize=10)
                    ax.set_ylabel("Frequency", fontsize=10)
                    ax.grid(axis='y', alpha=0.3, linestyle='--')
                    
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
            
            elif pd.api.types.is_string_dtype(df[selected_column]) or pd.api.types.is_categorical_dtype(df[selected_column]):
                st.markdown("**Value Distribution**")
                
                # Top values table
                value_counts = df[selected_column].value_counts().head(15)
                value_freq_df = pd.DataFrame({
                    'Value': value_counts.index.astype(str),
                    'Count': value_counts.values,
                    'Percentage': (value_counts.values / len(df) * 100).round(2)
                })
                value_freq_df['Percentage'] = value_freq_df['Percentage'].astype(str) + '%'
                
                st.dataframe(value_freq_df, use_container_width=True, hide_index=True, height=300)
                
                # Bar chart
                fig = px.bar(
                    x=value_counts.index.astype(str),
                    y=value_counts.values,
                    title=f"Top 15 Values in {selected_column}",
                    labels={'x': selected_column, 'y': 'Count'},
                    color_discrete_sequence=['#1f77b4']
                )
                fig.update_layout(height=350, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)



def render_inspection_section(df: pd.DataFrame):
    """
    Main render function for the inspection section
    
    Args:
        df: pandas DataFrame to inspect
    """
    st.markdown("### 🔍 Data Inspection")
    
    # Basic Information
    render_basic_info(df)
    
    st.markdown("---")
    
    # Data Preview
    render_data_preview(df)
    
    st.markdown("---")
    
    # Missing Data Patterns
    visualize_missing_patterns(df)
    
    st.markdown("---")
    
    # Column Details
    render_column_details(df)
    
    st.markdown("---")
    
    # Distribution Interpretation
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if numeric_cols:
        if st.checkbox("📊 Show Distribution Interpretation", key="show_dist_interp"):
            selected_col = st.selectbox(
                "Select column to interpret",
                numeric_cols,
                key="interp_col"
            )
            if selected_col:
                explain_distribution_shape(df, selected_col)
        
        st.markdown("---")
    
def inspect_missing_values(df: pd.DataFrame) -> dict:
    """
    Inspect missing values in DataFrame for API
    
    Args:
        df: pandas DataFrame to inspect
        
    Returns:
        dict with missing value information
    """
    missing_count = df.isnull().sum()
    missing_percent = (missing_count / len(df) * 100).round(2)
    
    # Create summary DataFrame
    summary_df = pd.DataFrame({
        'column': df.columns,
        'missing_count': missing_count.values,
        'missing_percent': missing_percent.values,
        'dtype': df.dtypes.astype(str).values
    })
    
    # Filter only columns with missing values
    summary_df = summary_df[summary_df['missing_count'] > 0].sort_values(
        'missing_percent', 
        ascending=False
    )
    
    return {
        'total_missing': int(df.isnull().sum().sum()),
        'total_cells': int(df.shape[0] * df.shape[1]),
        'missing_percentage': float((df.isnull().sum().sum() / (df.shape[0] * df.shape[1]) * 100)),
        'summary': summary_df
    }


def inspect_duplicates(df: pd.DataFrame) -> dict:
    """
    Inspect duplicate rows in DataFrame for API
    
    Args:
        df: pandas DataFrame to inspect
        
    Returns:
        dict with duplicate information
    """
    duplicate_count = df.duplicated().sum()
    duplicate_percent = (duplicate_count / len(df) * 100) if len(df) > 0 else 0
    
    return {
        'total_duplicates': int(duplicate_count),
        'total_rows': int(len(df)),
        'duplicate_percentage': float(duplicate_percent),
        'unique_rows': int(len(df) - duplicate_count)
    }


def inspect_data_types(df: pd.DataFrame) -> dict:
    """
    Inspect data types in DataFrame for API
    
    Args:
        df: pandas DataFrame to inspect
        
    Returns:
        dict with data type information
    """
    dtype_counts = df.dtypes.value_counts()
    
    return {
        'dtypes': df.dtypes.astype(str).to_dict(),
        'dtype_summary': {
            'numeric': int(len(df.select_dtypes(include=[np.number]).columns)),
            'categorical': int(len(df.select_dtypes(include=['object', 'category']).columns)),
            'datetime': int(len(df.select_dtypes(include=['datetime64']).columns)),
            'boolean': int(len(df.select_dtypes(include=['bool']).columns))
        }
    }


def inspect_outliers(df: pd.DataFrame, method: str = 'IQR') -> dict:
    """
    Inspect outliers in numeric columns for API
    
    Args:
        df: pandas DataFrame to inspect
        method: 'IQR' or 'zscore'
        
    Returns:
        dict with outlier information
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if not numeric_cols:
        return {
            'outlier_summary': pd.DataFrame(),
            'total_outliers': 0,
            'method': method
        }
    
    outlier_info = []
    
    for col in numeric_cols:
        col_data = df[col].dropna()
        
        if len(col_data) == 0:
            continue
        
        if method.upper() == 'IQR':
            outliers = detect_outliers_iqr(col_data)
        elif method.upper() == 'ZSCORE':
            outliers = detect_outliers_zscore(col_data)
        else:
            outliers = detect_outliers_iqr(col_data)
        
        outlier_count = outliers.sum()
        outlier_percent = (outlier_count / len(col_data) * 100) if len(col_data) > 0 else 0
        
        if outlier_count > 0:
            outlier_info.append({
                'column': col,
                'outlier_count': int(outlier_count),
                'outlier_percent': float(outlier_percent),
                'total_values': int(len(col_data))
            })
    
    summary_df = pd.DataFrame(outlier_info) if outlier_info else pd.DataFrame()
    
    return {
        'outlier_summary': summary_df,
        'total_outliers': int(sum([info['outlier_count'] for info in outlier_info])) if outlier_info else 0,
        'method': method,
        'columns_with_outliers': len(outlier_info)
    }
   