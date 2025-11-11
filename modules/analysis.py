"""
Data analysis module for statistical analysis
"""
import pandas as pd
import numpy as np
import streamlit as st
from typing import Dict, List
from scipy import stats


def calculate_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate descriptive statistics for all columns
    
    Args:
        df: pandas DataFrame
        
    Returns:
        DataFrame with statistics
    """
    numeric_df = df.select_dtypes(include=[np.number])
    
    if numeric_df.empty:
        return pd.DataFrame()
    
    stats_df = numeric_df.describe().T
    stats_df['median'] = numeric_df.median()
    stats_df['mode'] = numeric_df.mode().iloc[0] if not numeric_df.mode().empty else np.nan
    stats_df['skewness'] = numeric_df.skew()
    stats_df['kurtosis'] = numeric_df.kurtosis()
    stats_df['variance'] = numeric_df.var()
    
    # Reorder columns
    column_order = ['count', 'mean', 'median', 'mode', 'std', 'variance', 
                    'min', '25%', '50%', '75%', 'max', 'skewness', 'kurtosis']
    stats_df = stats_df[[col for col in column_order if col in stats_df.columns]]
    
    return stats_df.round(4)


def calculate_correlation_matrix(df: pd.DataFrame, method: str = 'pearson') -> pd.DataFrame:
    """
    Calculate correlation matrix
    
    Args:
        df: pandas DataFrame
        method: Correlation method (pearson, spearman, kendall)
        
    Returns:
        Correlation matrix DataFrame
    """
    numeric_df = df.select_dtypes(include=[np.number])
    
    if numeric_df.empty or len(numeric_df.columns) < 2:
        return pd.DataFrame()
    
    return numeric_df.corr(method=method).round(4)


def perform_normality_tests(df: pd.DataFrame, columns: List[str]) -> Dict:
    """
    Perform normality tests (Shapiro-Wilk and Kolmogorov-Smirnov)
    
    Args:
        df: pandas DataFrame
        columns: List of column names to test
        
    Returns:
        Dictionary with test results
    """
    results = {}
    
    for col in columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        
        data = df[col].dropna()
        
        if len(data) < 3:
            continue
        
        # Shapiro-Wilk test
        if len(data) <= 5000:  # Shapiro-Wilk works best for smaller samples
            shapiro_stat, shapiro_p = stats.shapiro(data)
        else:
            shapiro_stat, shapiro_p = np.nan, np.nan
        
        # Kolmogorov-Smirnov test
        ks_stat, ks_p = stats.kstest(data, 'norm', args=(data.mean(), data.std()))
        
        results[col] = {
            'shapiro_statistic': round(shapiro_stat, 4) if not np.isnan(shapiro_stat) else 'N/A',
            'shapiro_pvalue': round(shapiro_p, 4) if not np.isnan(shapiro_p) else 'N/A',
            'ks_statistic': round(ks_stat, 4),
            'ks_pvalue': round(ks_p, 4),
            'is_normal': shapiro_p > 0.05 if not np.isnan(shapiro_p) else ks_p > 0.05
        }
    
    return results


def calculate_frequency_tables(df: pd.DataFrame, column: str, top_n: int = 10) -> pd.DataFrame:
    """
    Calculate frequency table for categorical column
    
    Args:
        df: pandas DataFrame
        column: Column name
        top_n: Number of top values to show
        
    Returns:
        Frequency table DataFrame
    """
    value_counts = df[column].value_counts().head(top_n)
    percentages = (value_counts / len(df) * 100).round(2)
    
    freq_table = pd.DataFrame({
        'Value': value_counts.index,
        'Count': value_counts.values,
        'Percentage': percentages.values
    })
    
    return freq_table


def calculate_crosstab(df: pd.DataFrame, col1: str, col2: str) -> pd.DataFrame:
    """
    Calculate crosstab between two columns
    
    Args:
        df: pandas DataFrame
        col1: First column name
        col2: Second column name
        
    Returns:
        Crosstab DataFrame
    """
    return pd.crosstab(df[col1], df[col2], margins=True)


def render_analysis_section(df: pd.DataFrame):
    """
    Render the data analysis section in Streamlit
    
    Args:
        df: pandas DataFrame to analyze
    """
    st.markdown("### 📊 Data Analysis")
    
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Descriptive Statistics",
        "🔗 Correlation Analysis",
        "📊 Frequency Analysis",
        "🔬 Statistical Tests"
    ])
    
    with tab1:
        render_descriptive_stats_tab(df)
    
    with tab2:
        render_correlation_tab(df)
    
    with tab3:
        render_frequency_tab(df)
    
    with tab4:
        render_statistical_tests_tab(df)


def render_descriptive_stats_tab(df: pd.DataFrame):
    """Render descriptive statistics tab"""
    st.markdown("#### Summary Statistics")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if not numeric_cols:
        st.warning("No numeric columns found for statistical analysis")
        return
    
    stats_df = calculate_descriptive_stats(df)
    
    # Display full statistics table
    st.markdown("**Complete Statistical Summary**")
    st.dataframe(
        stats_df.style.background_gradient(cmap='RdYlGn', axis=1),
        use_container_width=True
    )
    
    # Key insights
    st.markdown("---")
    st.markdown("#### Key Insights")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Distribution Characteristics**")
        insights_data = []
        
        for col in numeric_cols[:5]:  # Top 5 columns
            skew = stats_df.loc[col, 'skewness']
            kurt = stats_df.loc[col, 'kurtosis']
            
            if abs(skew) < 0.5:
                skew_desc = "Symmetric"
            elif skew > 0:
                skew_desc = "Right-skewed"
            else:
                skew_desc = "Left-skewed"
            
            insights_data.append({
                "Column": col,
                "Skewness": f"{skew:.2f}",
                "Distribution": skew_desc
            })
        
        st.dataframe(pd.DataFrame(insights_data), hide_index=True, use_container_width=True)
    
    with col2:
        st.markdown("**Variability Analysis**")
        variability_data = []
        
        for col in numeric_cols[:5]:
            cv = (stats_df.loc[col, 'std'] / stats_df.loc[col, 'mean'] * 100) if stats_df.loc[col, 'mean'] != 0 else 0
            variability_data.append({
                "Column": col,
                "CV (%)": f"{cv:.2f}",
                "Std Dev": f"{stats_df.loc[col, 'std']:.2f}"
            })
        
        st.dataframe(pd.DataFrame(variability_data), hide_index=True, use_container_width=True)


def render_correlation_tab(df: pd.DataFrame):
    """Render correlation analysis tab"""
    st.markdown("#### Correlation Matrix")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_cols) < 2:
        st.warning("Need at least 2 numeric columns for correlation analysis")
        return
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        selected_cols = st.multiselect(
            "Select Columns for Correlation",
            numeric_cols,
            default=numeric_cols[:min(5, len(numeric_cols))]
        )
    
    with col2:
        method = st.selectbox(
            "Method",
            ["pearson", "spearman", "kendall"],
            help="Correlation calculation method"
        )
    
    if selected_cols and len(selected_cols) >= 2:
        corr_matrix = df[selected_cols].corr(method=method).round(4)
        
        st.dataframe(
            corr_matrix.style.background_gradient(cmap='coolwarm', vmin=-1, vmax=1),
            use_container_width=True
        )
        
        # Find strongest correlations
        st.markdown("---")
        st.markdown("**Strongest Correlations**")
        
        # Get upper triangle of correlation matrix
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        corr_pairs = corr_matrix.where(mask).stack().reset_index()
        corr_pairs.columns = ['Variable 1', 'Variable 2', 'Correlation']
        corr_pairs = corr_pairs.reindex(corr_pairs['Correlation'].abs().sort_values(ascending=False).index)
        
        top_correlations = corr_pairs.head(10)
        st.dataframe(
            top_correlations.style.background_gradient(
                subset=['Correlation'], 
                cmap='coolwarm', 
                vmin=-1, 
                vmax=1
            ),
            hide_index=True,
            use_container_width=True
        )


def render_frequency_tab(df: pd.DataFrame):
    """Render frequency analysis tab"""
    st.markdown("#### Frequency Analysis")
    
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    all_cols = categorical_cols + numeric_cols
    
    if not all_cols:
        st.warning("No columns available for frequency analysis")
        return
    
    selected_col = st.selectbox("Select Column", all_cols)
    
    if selected_col:
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"**Frequency Table: {selected_col}**")
            freq_table = calculate_frequency_tables(df, selected_col, top_n=15)
            st.dataframe(freq_table, hide_index=True, use_container_width=True)
        
        with col2:
            st.markdown("**Summary Statistics**")
            summary_data = {
                "Total Count": len(df[selected_col]),
                "Unique Values": df[selected_col].nunique(),
                "Missing Values": int(df[selected_col].isnull().sum()),
                "Most Common": str(df[selected_col].mode()[0]) if len(df[selected_col].mode()) > 0 else "N/A"
            }
            
            summary_df = pd.DataFrame({
                "Metric": list(summary_data.keys()),
                "Value": list(summary_data.values())
            })
            st.dataframe(summary_df, hide_index=True, use_container_width=True)


def render_statistical_tests_tab(df: pd.DataFrame):
    """Render statistical tests tab"""
    st.markdown("#### Normality Tests")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if not numeric_cols:
        st.warning("No numeric columns for statistical tests")
        return
    
    selected_cols = st.multiselect(
        "Select Columns to Test",
        numeric_cols,
        default=numeric_cols[:min(3, len(numeric_cols))]
    )
    
    if st.button("Run Normality Tests", type="primary"):
        if selected_cols:
            with st.spinner("Running tests..."):
                results = perform_normality_tests(df, selected_cols)
            
            if results:
                results_list = []
                for col, test_results in results.items():
                    results_list.append({
                        "Column": col,
                        "Shapiro-W": test_results['shapiro_statistic'],
                        "Shapiro p-value": test_results['shapiro_pvalue'],
                        "KS Statistic": test_results['ks_statistic'],
                        "KS p-value": test_results['ks_pvalue'],
                        "Normal?": "✅ Yes" if test_results['is_normal'] else "❌ No"
                    })
                
                results_df = pd.DataFrame(results_list)
                st.dataframe(results_df, hide_index=True, use_container_width=True)
                
                st.info("💡 **Interpretation:** p-value > 0.05 suggests data is normally distributed")
            else:
                st.warning("Could not perform tests on selected columns")