"""
Data visualization module with comprehensive plotting capabilities
"""
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Optional


def create_histogram(df: pd.DataFrame, column: str, bins: int = 30, color: str = '#636EFA') -> go.Figure:
    """Create interactive histogram"""
    fig = px.histogram(
        df, 
        x=column, 
        nbins=bins,
        title=f'Distribution of {column}',
        labels={column: column, 'count': 'Frequency'},
        color_discrete_sequence=[color]
    )
    
    # Add clear bar outlines in a darker shade of the chosen color
    import plotly.colors as pc
    
    # Darken the color for the outline
    try:
        base_rgb = pc.hex_to_rgb(color)
        # Make it darker by reducing RGB values by 30%
        outline_color = f'rgb({int(base_rgb[0] * 0.7)}, {int(base_rgb[1] * 0.7)}, {int(base_rgb[2] * 0.7)})'
    except:
        outline_color = 'rgba(0,0,0,0.5)'  # Fallback to semi-transparent black
    
    fig.update_traces(
        marker=dict(
            line=dict(
                color=outline_color,  # Darker shade of the chosen color
                width=1.5              # Outline width
            )
        )
    )
    
    fig.update_layout(
        showlegend=False,
        height=500,
        hovermode='x unified',
        bargap=0.05  # Minimal gap, bars touch but outlines are visible
    )
    return fig

def create_kde_plot(df: pd.DataFrame, column: str, color: str = '#FF6692') -> go.Figure:
    """Create KDE (Kernel Density Estimation) plot"""
    from scipy.stats import gaussian_kde
    
    data = df[column].dropna()
    kde = gaussian_kde(data)
    x_range = np.linspace(data.min(), data.max(), 100)
    y = kde(x_range)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x_range,
        y=y,
        mode='lines',
        name='KDE',
        fill='tozeroy',
        line=dict(color=color, width=2)
    ))
    
    fig.update_layout(
        title=f'Kernel Density Estimation - {column}',
        xaxis_title=column,
        yaxis_title='Density',
        height=500,
        hovermode='x unified'
    )
    
    return fig


def create_box_plot(df: pd.DataFrame, columns: List[str], color: str = '#636EFA') -> go.Figure:
    """Create box plot for multiple columns"""
    import plotly.colors as pc
    
    fig = go.Figure()
    
    # Generate colors based on the chosen color
    if len(columns) > 1:
        base_rgb = pc.hex_to_rgb(color)
        colors = []
        for i in range(len(columns)):
            # Create variations of the base color
            intensity = 0.4 + (0.6 * i / max(len(columns) - 1, 1))
            new_color = f'rgb({int(base_rgb[0] * intensity)}, {int(base_rgb[1] * intensity)}, {int(base_rgb[2] * intensity)})'
            colors.append(new_color)
    else:
        colors = [color]
    
    for idx, col in enumerate(columns):
        fig.add_trace(go.Box(
            y=df[col].dropna(),
            name=col,
            boxmean='sd',
            marker_color=colors[idx],
            line=dict(color=colors[idx])
        ))
    
    fig.update_layout(
        title='Box Plot Comparison',
        yaxis_title='Values',
        height=500,
        showlegend=True if len(columns) > 1 else False  # Hide legend for single column
    )
    
    return fig


def create_violin_plot(df: pd.DataFrame, columns: List[str], color: str = '#636EFA') -> go.Figure:
    """Create violin plot"""
    fig = go.Figure()
    
    colors = px.colors.sample_colorscale("Blues", [n/(len(columns)-1) if len(columns) > 1 else 0.5 for n in range(len(columns))])
    
    for idx, col in enumerate(columns):
        fig.add_trace(go.Violin(
            y=df[col].dropna(),
            name=col,
            box_visible=True,
            meanline_visible=True,
            marker_color=color if len(columns) == 1 else colors[idx]
        ))
    
    fig.update_layout(
        title='Violin Plot Comparison',
        yaxis_title='Values',
        height=500
    )
    
    return fig


def create_scatter_plot(
    df: pd.DataFrame, 
    x_col: str, 
    y_col: str, 
    color_col: Optional[str] = None,
    size_col: Optional[str] = None,
    color: str = '#636EFA'
) -> go.Figure:
    """Create scatter plot with optional color and size encoding"""
    if color_col:
        # If color column is specified, use it for coloring
        fig = px.scatter(
            df,
            x=x_col,
            y=y_col,
            color=color_col,
            size=size_col,
            title=f'{y_col} vs {x_col}',
            trendline="ols" if pd.api.types.is_numeric_dtype(df[x_col]) else None,
            hover_data=df.columns
        )
    else:
        # Otherwise use the single color
        fig = px.scatter(
            df,
            x=x_col,
            y=y_col,
            size=size_col,
            title=f'{y_col} vs {x_col}',
            trendline="ols" if pd.api.types.is_numeric_dtype(df[x_col]) else None,
            hover_data=df.columns,
            color_discrete_sequence=[color]
        )
    
    fig.update_layout(height=500)
    return fig


def create_line_plot(df: pd.DataFrame, x_col: str, y_cols: List[str], color: str = '#636EFA') -> go.Figure:
    """Create line plot"""
    fig = go.Figure()
    
    # Generate color variations if multiple lines
    if len(y_cols) > 1:
        colors = px.colors.sample_colorscale("Blues", [n/(len(y_cols)-1) for n in range(len(y_cols))])
    else:
        colors = [color]
    
    for idx, y_col in enumerate(y_cols):
        fig.add_trace(go.Scatter(
            x=df[x_col],
            y=df[y_col],
            mode='lines+markers',
            name=y_col,
            line=dict(color=colors[idx])
        ))
    
    fig.update_layout(
        title=f'Line Plot: {", ".join(y_cols)} over {x_col}',
        xaxis_title=x_col,
        yaxis_title='Values',
        height=500,
        hovermode='x unified'
    )
    
    return fig


def create_bar_chart(df: pd.DataFrame, x_col: str, y_col: str, orientation: str = 'v', color: str = '#636EFA') -> go.Figure:
    """Create bar chart"""
    if orientation == 'v':
        fig = px.bar(
            df,
            x=x_col,
            y=y_col,
            title=f'{y_col} by {x_col}',
            text_auto=True,
            color_discrete_sequence=[color]
        )
    else:
        fig = px.bar(
            df,
            x=y_col,
            y=x_col,
            title=f'{y_col} by {x_col}',
            orientation='h',
            text_auto=True,
            color_discrete_sequence=[color]
        )
    
    fig.update_layout(height=500)
    return fig


def create_pie_chart(df: pd.DataFrame, column: str, top_n: int = 10, color: str = '#636EFA', 
                     value_column: Optional[str] = None, agg_func: str = 'sum') -> go.Figure:
    """Create pie chart with optional groupby aggregation"""
    import plotly.colors as pc
    
    # If value_column is provided, do groupby aggregation
    if value_column and value_column in df.columns:
        if agg_func == 'sum':
            data = df.groupby(column)[value_column].sum().nlargest(top_n)
        elif agg_func == 'mean':
            data = df.groupby(column)[value_column].mean().nlargest(top_n)
        elif agg_func == 'median':
            data = df.groupby(column)[value_column].median().nlargest(top_n)
        elif agg_func == 'count':
            data = df.groupby(column)[value_column].count().nlargest(top_n)
        elif agg_func == 'min':
            data = df.groupby(column)[value_column].min().nlargest(top_n)
        elif agg_func == 'max':
            data = df.groupby(column)[value_column].max().nlargest(top_n)
        else:
            data = df.groupby(column)[value_column].sum().nlargest(top_n)
        
        title_suffix = f' ({agg_func.title()} of {value_column})'
    else:
        # Default: value counts
        data = df[column].value_counts().head(top_n)
        title_suffix = ' (Count)'
    
    # Generate color palette based on the chosen color
    base_rgb = pc.hex_to_rgb(color)
    colors = []
    for i in range(len(data)):
        # Create gradients from light to dark based on the base color
        intensity = 0.3 + (0.7 * i / max(len(data) - 1, 1))  # Range from 30% to 100%
        new_color = f'rgb({int(base_rgb[0] * intensity)}, {int(base_rgb[1] * intensity)}, {int(base_rgb[2] * intensity)})'
        colors.append(new_color)
    
    fig = go.Figure(data=[go.Pie(
        labels=data.index,
        values=data.values,
        hole=0,
        textinfo='label+percent',
        textposition='auto',
        marker=dict(colors=colors)
    )])
    
    fig.update_layout(
        title=f'Distribution of {column}{title_suffix}',
        height=500
    )
    
    return fig


def create_donut_chart(df: pd.DataFrame, column: str, top_n: int = 10, color: str = '#636EFA',
                      value_column: Optional[str] = None, agg_func: str = 'sum') -> go.Figure:
    """Create donut chart with optional groupby aggregation"""
    import plotly.colors as pc
    
    # If value_column is provided, do groupby aggregation
    if value_column and value_column in df.columns:
        if agg_func == 'sum':
            data = df.groupby(column)[value_column].sum().nlargest(top_n)
        elif agg_func == 'mean':
            data = df.groupby(column)[value_column].mean().nlargest(top_n)
        elif agg_func == 'median':
            data = df.groupby(column)[value_column].median().nlargest(top_n)
        elif agg_func == 'count':
            data = df.groupby(column)[value_column].count().nlargest(top_n)
        elif agg_func == 'min':
            data = df.groupby(column)[value_column].min().nlargest(top_n)
        elif agg_func == 'max':
            data = df.groupby(column)[value_column].max().nlargest(top_n)
        else:
            data = df.groupby(column)[value_column].sum().nlargest(top_n)
        
        title_suffix = f' ({agg_func.title()} of {value_column})'
        center_text = f'{agg_func.title()}<br>{value_column}'
    else:
        # Default: value counts
        data = df[column].value_counts().head(top_n)
        title_suffix = ' (Count)'
        center_text = 'Count'
    
    # Generate color palette based on the chosen color
    base_rgb = pc.hex_to_rgb(color)
    colors = []
    for i in range(len(data)):
        # Create gradients from light to dark based on the base color
        intensity = 0.3 + (0.7 * i / max(len(data) - 1, 1))  # Range from 30% to 100%
        new_color = f'rgb({int(base_rgb[0] * intensity)}, {int(base_rgb[1] * intensity)}, {int(base_rgb[2] * intensity)})'
        colors.append(new_color)
    
    fig = go.Figure(data=[go.Pie(
        labels=data.index,
        values=data.values,
        hole=0.4,
        textinfo='label+percent',
        textposition='auto',
        marker=dict(colors=colors)
    )])
    
    fig.update_layout(
        title=f'Distribution of {column}{title_suffix}',
        height=500,
        annotations=[dict(text=center_text, x=0.5, y=0.5, font_size=14, showarrow=False)]
    )
    
    return fig


def create_heatmap(df: pd.DataFrame, columns: List[str], method: str = 'pearson', color: str = '#636EFA') -> go.Figure:
    """Create correlation heatmap"""
    corr_matrix = df[columns].corr(method=method)
    
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.columns,
        colorscale='RdBu',
        zmid=0,
        text=corr_matrix.values.round(2),
        texttemplate='%{text}',
        textfont={"size": 10},
        colorbar=dict(title="Correlation")
    ))
    
    fig.update_layout(
        title='Correlation Heatmap',
        height=600,
        width=700
    )
    
    return fig


def create_pair_plot(df: pd.DataFrame, columns: List[str], color: str = '#636EFA') -> go.Figure:
    """Create pair plot (scatter matrix)"""
    fig = px.scatter_matrix(
        df,
        dimensions=columns,
        title='Pair Plot',
        height=800,
        color_discrete_sequence=[color]
    )
    
    fig.update_traces(diagonal_visible=False, showupperhalf=False)
    return fig


def create_area_chart(df: pd.DataFrame, x_col: str, y_cols: List[str], color: str = '#636EFA') -> go.Figure:
    """Create area chart"""
    fig = go.Figure()
    
    # Generate color variations if multiple areas
    if len(y_cols) > 1:
        colors = px.colors.sample_colorscale("Blues", [n/(len(y_cols)-1) for n in range(len(y_cols))])
    else:
        colors = [color]
    
    for idx, y_col in enumerate(y_cols):
        fig.add_trace(go.Scatter(
            x=df[x_col],
            y=df[y_col],
            mode='lines',
            name=y_col,
            fill='tonexty' if y_col != y_cols[0] else 'tozeroy',
            stackgroup='one',
            line=dict(color=colors[idx])
        ))
    
    fig.update_layout(
        title=f'Area Chart: {", ".join(y_cols)} over {x_col}',
        xaxis_title=x_col,
        yaxis_title='Values',
        height=500
    )
    
    return fig


def create_3d_scatter(df: pd.DataFrame, x_col: str, y_col: str, z_col: str, color_col: Optional[str] = None, color: str = '#636EFA') -> go.Figure:
    """Create 3D scatter plot"""
    if color_col:
        fig = px.scatter_3d(
            df,
            x=x_col,
            y=y_col,
            z=z_col,
            color=color_col,
            title=f'3D Scatter: {x_col}, {y_col}, {z_col}'
        )
    else:
        fig = px.scatter_3d(
            df,
            x=x_col,
            y=y_col,
            z=z_col,
            title=f'3D Scatter: {x_col}, {y_col}, {z_col}',
            color_discrete_sequence=[color]
        )
    
    fig.update_layout(height=600)
    return fig


def render_visualization_section(df: pd.DataFrame, color: str = "#1f77b4"):
    """
    Render comprehensive visualization section in Streamlit
    
    Args:
        df: pandas DataFrame to visualize
        color: hex color code for visualizations (default: "#1f77b4")
    
    Returns:
        dict with "figures" list and "meta" dict for export functionality
    """
    st.markdown("### 📊 Data Visualization")
    
    # Store all generated figures for export
    all_figures = []
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Distribution Plots",
        "📊 Categorical Plots",
        "🔗 Relationship Plots",
        "🗺️ Correlation Analysis",
        "📉 Advanced Plots"
    ])
    
    with tab1:
        figs = render_distribution_plots(df, color)
        if figs:
            all_figures.extend(figs)
    
    with tab2:
        figs = render_categorical_plots(df, color)
        if figs:
            all_figures.extend(figs)
    
    with tab3:
        figs = render_relationship_plots(df, color)
        if figs:
            all_figures.extend(figs)
    
    with tab4:
        figs = render_correlation_plots(df, color)
        if figs:
            all_figures.extend(figs)
    
    with tab5:
        figs = render_advanced_plots(df, color)
        if figs:
            all_figures.extend(figs)
    
    # Return in the format expected by app.py
    return {
        "figures": all_figures,
        "meta": {
            "color": color,
            "num_plots": len(all_figures),
            "timestamp": pd.Timestamp.now().isoformat()
        }
    }


def render_distribution_plots(df: pd.DataFrame, color: str = "#1f77b4"):
    """Render distribution visualization tab"""
    st.markdown("#### Distribution Analysis")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if not numeric_cols:
        st.warning("No numeric columns for distribution plots")
        return []
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        selected_col = st.selectbox("Select Column", numeric_cols, key="dist_col")
    
    with col2:
        plot_type = st.selectbox(
            "Plot Type",
            ["Histogram", "KDE", "Box Plot", "Violin Plot"],
            key="dist_type"
        )
    
    figures = []
    if selected_col:
        if plot_type == "Histogram":
            bins = st.slider("Number of Bins", 10, 100, 30, key="hist_bins")
            fig = create_histogram(df, selected_col, bins, color)
        elif plot_type == "KDE":
            fig = create_kde_plot(df, selected_col, color)
        elif plot_type == "Box Plot":
            fig = create_box_plot(df, [selected_col], color)
        else:  # Violin
            fig = create_violin_plot(df, [selected_col], color)
        
        st.plotly_chart(fig, use_container_width=True)
        figures.append(fig)
        
        # Display statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Mean", f"{df[selected_col].mean():.2f}")
        with col2:
            st.metric("Median", f"{df[selected_col].median():.2f}")
        with col3:
            st.metric("Std Dev", f"{df[selected_col].std():.2f}")
        with col4:
            st.metric("Range", f"{df[selected_col].max() - df[selected_col].min():.2f}")
    
    return figures


def render_categorical_plots(df: pd.DataFrame, color: str = "#1f77b4"):
    """Render categorical visualization tab"""
    st.markdown("#### Categorical Analysis")
    
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    all_cols = categorical_cols + numeric_cols
    
    if not all_cols:
        st.warning("No columns available for categorical plots")
        return []
    
    # Row 1: Main selections
    col1, col2 = st.columns([2, 1])
    
    with col1:
        selected_col = st.selectbox("Select Category Column", all_cols, key="cat_col")
    
    with col2:
        plot_type = st.selectbox(
            "Plot Type",
            ["Bar Chart", "Horizontal Bar", "Pie Chart", "Donut Chart"],
            key="cat_type"
        )
    
    # Row 2: Advanced options
    if plot_type in ["Pie Chart", "Donut Chart"]:
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            # Option to aggregate by a numeric column
            value_mode = st.radio(
                "Value Mode",
                ["Count occurrences", "Aggregate numeric column"],
                key="cat_value_mode",
                horizontal=True
            )
        
        with col2:
            top_n = st.slider("Show Top N", 3, 20, 10, key="pie_top_n")
        
        with col3:
            if value_mode == "Aggregate numeric column":
                if not numeric_cols:
                    st.warning("No numeric columns available")
                    value_column = None
                    agg_func = 'sum'
                else:
                    value_column = st.selectbox("Value Column", numeric_cols, key="cat_value_col")
                    agg_func = st.selectbox(
                        "Aggregation",
                        ["sum", "mean", "median", "count", "min", "max"],
                        key="cat_agg_func"
                    )
            else:
                value_column = None
                agg_func = 'sum'
        
        # Pie and Donut don't have sort options in this implementation
        sort_order = "Descending"  # Default for consistency
        
    else:
        # Bar charts - with sorting option
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            value_mode = st.radio(
                "Value Mode",
                ["Count occurrences", "Aggregate numeric column"],
                key="cat_value_mode",
                horizontal=True
            )
        
        with col2:
            top_n = st.slider("Show Top N", 5, 30, 15, key="bar_top_n")
        
        # Add sorting control for bar charts - THIS IS THE NEW SECTION
        st.markdown("---")
        sort_order = st.radio(
            "Sort Order",
            ["Descending", "Ascending", "No Sort"],
            key="bar_sort_order",
            horizontal=True,
            help="Choose how to sort the bars: Descending (high to low), Ascending (low to high), or No Sort (original order)"
        )
        
        with col3:
            if value_mode == "Aggregate numeric column":
                if not numeric_cols:
                    st.warning("No numeric columns available")
                    value_column = None
                    agg_func = 'sum'
                else:
                    value_column = st.selectbox("Value Column", numeric_cols, key="cat_value_col")
                    agg_func = st.selectbox(
                        "Aggregation",
                        ["sum", "mean", "median", "count", "min", "max"],
                        key="cat_agg_func"
                    )
            else:
                value_column = None
                agg_func = 'sum'
    
    figures = []
    if selected_col:
        try:
            if plot_type in ["Bar Chart", "Horizontal Bar"]:
                # For bar chart, show value counts or aggregation WITH SORTING
                if value_mode == "Aggregate numeric column" and value_column:
                    # Group by and aggregate
                    if agg_func == 'sum':
                        grouped_data = df.groupby(selected_col)[value_column].sum()
                    elif agg_func == 'mean':
                        grouped_data = df.groupby(selected_col)[value_column].mean()
                    elif agg_func == 'median':
                        grouped_data = df.groupby(selected_col)[value_column].median()
                    elif agg_func == 'count':
                        grouped_data = df.groupby(selected_col)[value_column].count()
                    elif agg_func == 'min':
                        grouped_data = df.groupby(selected_col)[value_column].min()
                    elif agg_func == 'max':
                        grouped_data = df.groupby(selected_col)[value_column].max()
                    
                    # Apply sorting based on user selection
                    if sort_order == "Descending":
                        data = grouped_data.nlargest(top_n).reset_index()
                    elif sort_order == "Ascending":
                        data = grouped_data.nsmallest(top_n).reset_index()
                    else:  # No Sort
                        data = grouped_data.head(top_n).reset_index()
                    
                    data.columns = [selected_col, f'{agg_func.title()} of {value_column}']
                    y_col = f'{agg_func.title()} of {value_column}'
                else:
                    # Value counts
                    value_counts = df[selected_col].value_counts()
                    
                    # Apply sorting based on user selection
                    if sort_order == "Descending":
                        data = value_counts.head(top_n).reset_index()
                    elif sort_order == "Ascending":
                        data = value_counts.sort_values(ascending=True).head(top_n).reset_index()
                    else:  # No Sort - original order from dataframe
                        data = value_counts.head(top_n).reset_index()
                    
                    data.columns = [selected_col, 'Count']
                    y_col = 'Count'
                
                orientation = 'h' if plot_type == "Horizontal Bar" else 'v'
                fig = create_bar_chart(data, selected_col, y_col, orientation=orientation, color=color)
                
            elif plot_type == "Pie Chart":
                if value_mode == "Aggregate numeric column" and value_column:
                    fig = create_pie_chart(df, selected_col, top_n, color, value_column, agg_func)
                else:
                    fig = create_pie_chart(df, selected_col, top_n, color)
                    
            else:  # Donut Chart
                if value_mode == "Aggregate numeric column" and value_column:
                    fig = create_donut_chart(df, selected_col, top_n, color, value_column, agg_func)
                else:
                    fig = create_donut_chart(df, selected_col, top_n, color)
            
            st.plotly_chart(fig, use_container_width=True)
            figures.append(fig)
            
            # Show summary statistics
            if value_mode == "Aggregate numeric column" and value_column:
                st.markdown("**Summary Statistics**")
                col1, col2, col3, col4 = st.columns(4)
                
                grouped = df.groupby(selected_col)[value_column]
                
                with col1:
                    st.metric("Total Groups", df[selected_col].nunique())
                with col2:
                    st.metric("Total Sum", f"{df[value_column].sum():,.2f}")
                with col3:
                    st.metric("Overall Mean", f"{df[value_column].mean():,.2f}")
                with col4:
                    st.metric("Overall Median", f"{df[value_column].median():,.2f}")
        
        except Exception as e:
            st.error(f"Error creating plot: {str(e)}")
    
    return figures


def render_relationship_plots(df: pd.DataFrame, color: str = "#1f77b4"):
    """Render relationship visualization tab"""
    st.markdown("#### Relationship Analysis")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    all_cols = df.columns.tolist()
    
    if len(numeric_cols) < 2:
        st.warning("Need at least 2 numeric columns for relationship plots")
        return []
    
    plot_type = st.selectbox(
        "Plot Type",
        ["Scatter Plot", "Line Plot", "Area Chart"],
        key="rel_type"
    )
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        x_col = st.selectbox("X-Axis", all_cols, key="rel_x")
    
    with col2:
        if plot_type == "Scatter Plot":
            y_col = st.selectbox("Y-Axis", numeric_cols, key="rel_y")
        else:
            y_cols = st.multiselect(
                "Y-Axis (Multiple)",
                numeric_cols,
                default=[numeric_cols[0]],
                key="rel_y_multi"
            )
    
    with col3:
        if plot_type == "Scatter Plot":
            color_col = st.selectbox(
                "Color By (Optional)",
                [None] + all_cols,
                key="rel_color"
            )
    
    figures = []
    if plot_type == "Scatter Plot" and x_col and y_col:
        fig = create_scatter_plot(df, x_col, y_col, color_col, color=color)
        st.plotly_chart(fig, use_container_width=True)
        figures.append(fig)
    elif plot_type in ["Line Plot", "Area Chart"] and x_col and y_cols:
        if plot_type == "Line Plot":
            fig = create_line_plot(df, x_col, y_cols, color)
        else:
            fig = create_area_chart(df, x_col, y_cols, color)
        st.plotly_chart(fig, use_container_width=True)
        figures.append(fig)
    
    return figures


def render_correlation_plots(df: pd.DataFrame, color: str = "#1f77b4"):
    """Render correlation visualization tab"""
    st.markdown("#### Correlation Analysis")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_cols) < 2:
        st.warning("Need at least 2 numeric columns for correlation analysis")
        return []
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        selected_cols = st.multiselect(
            "Select Columns",
            numeric_cols,
            default=numeric_cols[:min(6, len(numeric_cols))],
            key="corr_cols"
        )
    
    with col2:
        method = st.selectbox(
            "Method",
            ["pearson", "spearman", "kendall"],
            key="corr_method"
        )
    
    figures = []
    if selected_cols and len(selected_cols) >= 2:
        fig = create_heatmap(df, selected_cols, method, color)
        st.plotly_chart(fig, use_container_width=True)
        figures.append(fig)
    
    return figures


def render_advanced_plots(df: pd.DataFrame, color: str = "#1f77b4"):
    """Render advanced visualization tab"""
    st.markdown("#### Advanced Visualizations")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    plot_type = st.selectbox(
        "Plot Type",
        ["Pair Plot", "3D Scatter", "Multi-Box Plot"],
        key="adv_type"
    )
    
    figures = []
    
    if plot_type == "Pair Plot":
        if len(numeric_cols) < 2:
            st.warning("Need at least 2 numeric columns")
            return []
        
        selected_cols = st.multiselect(
            "Select Columns (2-5 recommended)",
            numeric_cols,
            default=numeric_cols[:min(4, len(numeric_cols))],
            key="pair_cols"
        )
        
        if selected_cols and len(selected_cols) >= 2:
            with st.spinner("Creating pair plot..."):
                fig = create_pair_plot(df, selected_cols, color)
                st.plotly_chart(fig, use_container_width=True)
                figures.append(fig)
    
    elif plot_type == "3D Scatter":
        if len(numeric_cols) < 3:
            st.warning("Need at least 3 numeric columns")
            return []
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            x_col = st.selectbox("X-Axis", numeric_cols, key="3d_x")
        with col2:
            y_col = st.selectbox("Y-Axis", numeric_cols, index=1 if len(numeric_cols) > 1 else 0, key="3d_y")
        with col3:
            z_col = st.selectbox("Z-Axis", numeric_cols, index=2 if len(numeric_cols) > 2 else 0, key="3d_z")
        with col4:
            color_col = st.selectbox("Color By (Optional)", [None] + df.columns.tolist(), key="3d_color")
        
        if x_col and y_col and z_col:
            fig = create_3d_scatter(df, x_col, y_col, z_col, color_col, color)
            st.plotly_chart(fig, use_container_width=True)
            figures.append(fig)
    
    else:  # Multi-Box Plot
        selected_cols = st.multiselect(
            "Select Columns",
            numeric_cols,
            default=numeric_cols[:min(5, len(numeric_cols))],
            key="multibox_cols"
        )
        
        if selected_cols:
            fig = create_box_plot(df, selected_cols, color)
            st.plotly_chart(fig, use_container_width=True)
            figures.append(fig)
    
    return figures


def render_before_after_comparison(color: str = "#1f77b4"):
    """Render before and after cleaning comparison"""
    st.markdown("#### 🔄 Before & After Cleaning Comparison")
    
    # Get both datasets from session state
    df_original = st.session_state.get('df_original')
    df_cleaned = st.session_state.get('df_cleaned')
    
    if df_original is None:
        st.warning("No original dataset found")
        return []
    
    if df_cleaned is None:
        st.info("No cleaning has been performed yet. The datasets are identical.")
        df_cleaned = df_original
    
    figures = []
    
    # Summary comparison
    st.markdown("##### 📊 Dataset Summary")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            "Rows", 
            f"{len(df_cleaned):,}",
            delta=f"{len(df_cleaned) - len(df_original):,}"
        )
    
    with col2:
        missing_before = df_original.isnull().sum().sum()
        missing_after = df_cleaned.isnull().sum().sum()
        st.metric(
            "Missing Values",
            f"{missing_after:,}",
            delta=f"{missing_after - missing_before:,}",
            delta_color="inverse"
        )
    
    with col3:
        dupes_before = df_original.duplicated().sum()
        dupes_after = df_cleaned.duplicated().sum()
        st.metric(
            "Duplicates",
            f"{dupes_after:,}",
            delta=f"{dupes_after - dupes_before:,}",
            delta_color="inverse"
        )
    
    st.markdown("---")
    
    # Select column for comparison
    numeric_cols = df_original.select_dtypes(include=[np.number]).columns.tolist()
    
    if not numeric_cols:
        st.warning("No numeric columns for comparison")
        return figures
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        selected_col = st.selectbox(
            "Select Column to Compare",
            numeric_cols,
            key="compare_col"
        )
    
    with col2:
        comparison_type = st.selectbox(
            "Comparison Type",
            ["Histograms", "Box Plots", "Statistics Table"],
            key="compare_type"
        )
    
    if selected_col:
        if comparison_type == "Histograms":
            # Create side-by-side histograms
            from plotly.subplots import make_subplots
            import plotly.graph_objects as go
            import plotly.colors as pc
            
            fig = make_subplots(
                rows=1, cols=2,
                subplot_titles=("Before Cleaning", "After Cleaning")
            )
            
            # Before histogram
            fig.add_trace(
                go.Histogram(
                    x=df_original[selected_col].dropna(),
                    name="Before",
                    marker_color=color,
                    opacity=0.7,
                    nbinsx=30
                ),
                row=1, col=1
            )
            
            # After histogram
            base_rgb = pc.hex_to_rgb(color)
            darker_color = f'rgb({int(base_rgb[0] * 0.7)}, {int(base_rgb[1] * 0.7)}, {int(base_rgb[2] * 0.7)})'
            
            fig.add_trace(
                go.Histogram(
                    x=df_cleaned[selected_col].dropna(),
                    name="After",
                    marker_color=darker_color,
                    opacity=0.7,
                    nbinsx=30
                ),
                row=1, col=2
            )
            
            fig.update_layout(
                title=f"Distribution Comparison: {selected_col}",
                height=500,
                showlegend=True
            )
            
            fig.update_xaxes(title_text=selected_col, row=1, col=1)
            fig.update_xaxes(title_text=selected_col, row=1, col=2)
            fig.update_yaxes(title_text="Frequency", row=1, col=1)
            fig.update_yaxes(title_text="Frequency", row=1, col=2)
            
            st.plotly_chart(fig, use_container_width=True)
            figures.append(fig)
        
        elif comparison_type == "Box Plots":
            # Create side-by-side box plots
            fig = go.Figure()
            
            fig.add_trace(go.Box(
                y=df_original[selected_col].dropna(),
                name="Before Cleaning",
                marker_color=color,
                boxmean='sd'
            ))
            
            import plotly.colors as pc
            base_rgb = pc.hex_to_rgb(color)
            darker_color = f'rgb({int(base_rgb[0] * 0.7)}, {int(base_rgb[1] * 0.7)}, {int(base_rgb[2] * 0.7)})'
            
            fig.add_trace(go.Box(
                y=df_cleaned[selected_col].dropna(),
                name="After Cleaning",
                marker_color=darker_color,
                boxmean='sd'
            ))
            
            fig.update_layout(
                title=f"Box Plot Comparison: {selected_col}",
                yaxis_title=selected_col,
                height=500
            )
            
            st.plotly_chart(fig, use_container_width=True)
            figures.append(fig)
        
        else:  # Statistics Table
            st.markdown("##### 📈 Statistical Comparison")
            
            stats_data = {
                "Metric": ["Count", "Mean", "Median", "Std Dev", "Min", "Max", "Missing", "Outliers (IQR)"],
                "Before Cleaning": [
                    len(df_original[selected_col].dropna()),
                    f"{df_original[selected_col].mean():.2f}",
                    f"{df_original[selected_col].median():.2f}",
                    f"{df_original[selected_col].std():.2f}",
                    f"{df_original[selected_col].min():.2f}",
                    f"{df_original[selected_col].max():.2f}",
                    df_original[selected_col].isnull().sum(),
                    detect_outliers_iqr(df_original[selected_col]).sum()
                ],
                "After Cleaning": [
                    len(df_cleaned[selected_col].dropna()),
                    f"{df_cleaned[selected_col].mean():.2f}",
                    f"{df_cleaned[selected_col].median():.2f}",
                    f"{df_cleaned[selected_col].std():.2f}",
                    f"{df_cleaned[selected_col].min():.2f}",
                    f"{df_cleaned[selected_col].max():.2f}",
                    df_cleaned[selected_col].isnull().sum(),
                    detect_outliers_iqr(df_cleaned[selected_col]).sum()
                ]
            }
            
            stats_df = pd.DataFrame(stats_data)
            st.dataframe(stats_df, use_container_width=True, hide_index=True)
    
    return figures


def detect_outliers_iqr(series: pd.Series) -> pd.Series:
    """Helper function to detect outliers using IQR method"""
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return (series < lower_bound) | (series > upper_bound)