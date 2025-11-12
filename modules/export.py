"""
Enhanced export module with comparison reports and selective plot export
"""
import streamlit as st
import pandas as pd
from io import BytesIO
from datetime import datetime
import sys
from pathlib import Path
import zipfile
import io


project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.helpers import create_summary_report


def render_export_section(df_original: pd.DataFrame, df_cleaned: pd.DataFrame):
    """
    Render export section with download options
    
    Args:
        df_original: Original DataFrame
        df_cleaned: Cleaned DataFrame
    """
    st.markdown("### 📦 Export Results")
    st.markdown("Download your cleaned data and analysis reports")
    
    # Summary comparison
    st.markdown("---")
    st.markdown("#### 📊 Cleaning Summary")
    
    summary = create_summary_report(df_original, df_cleaned)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Rows Processed",
            f"{summary['rows_cleaned']:,}",
            delta=f"{summary['rows_removed']:,} removed" if summary['rows_removed'] != 0 else "No change"
        )
    
    with col2:
        st.metric(
            "Missing Values",
            f"{summary['missing_cleaned']:,}",
            delta=f"-{summary['missing_removed']:,}" if summary['missing_removed'] > 0 else "No change"
        )
    
    with col3:
        st.metric(
            "Duplicates",
            f"{summary['duplicates_cleaned']:,}",
            delta=f"-{summary['duplicates_removed']:,}" if summary['duplicates_removed'] > 0 else "No change"
        )
    
    with col4:
        st.metric(
            "Memory Size",
            f"{summary['memory_cleaned_mb']:.2f} MB",
            delta=f"{summary['memory_cleaned_mb'] - summary['memory_original_mb']:.2f} MB"
        )
    
    # Detailed comparison table
    st.markdown("---")
    st.markdown("**Detailed Comparison**")
    
    comparison_data = {
        'Metric': [
            'Total Rows', 'Total Columns', 'Missing Values', 'Duplicate Rows',
            'Numeric Columns', 'Text Columns', 'Memory Usage (MB)'
        ],
        'Original': [
            summary['rows_original'],
            summary['columns_original'],
            summary['missing_original'],
            summary['duplicates_original'],
            len(df_original.select_dtypes(include=['number']).columns),
            len(df_original.select_dtypes(include=['object']).columns),
            summary['memory_original_mb']
        ],
        'Cleaned': [
            summary['rows_cleaned'],
            summary['columns_cleaned'],
            summary['missing_cleaned'],
            summary['duplicates_cleaned'],
            len(df_cleaned.select_dtypes(include=['number']).columns),
            len(df_cleaned.select_dtypes(include=['object']).columns),
            summary['memory_cleaned_mb']
        ],
        'Change': [
            summary['rows_removed'],
            summary['columns_cleaned'] - summary['columns_original'],
            -summary['missing_removed'],
            -summary['duplicates_removed'],
            len(df_cleaned.select_dtypes(include=['number']).columns) - len(df_original.select_dtypes(include=['number']).columns),
            len(df_cleaned.select_dtypes(include=['object']).columns) - len(df_original.select_dtypes(include=['object']).columns),
            round(summary['memory_cleaned_mb'] - summary['memory_original_mb'], 2)
        ]
    }
    
    comparison_df = pd.DataFrame(comparison_data)
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)
    
    # Export options
    st.markdown("---")
    st.markdown("### 💾 Download Options")
    
    tab1, tab2, tab3, tab4 = st.tabs(["📄 Cleaned Data", "📊 Reports", "📈 Visualizations", "📦 Package"])
    
    with tab1:
        render_cleaned_data_export(df_cleaned)
    
    with tab2:
        render_reports_export(df_original, df_cleaned, comparison_df)
    
    with tab3:
        render_visualizations_export()
    
    with tab4:
        render_package_export(df_original, df_cleaned, comparison_df)


def render_cleaned_data_export(df: pd.DataFrame):
    """Render cleaned data export options"""
    st.markdown("#### Download Cleaned Dataset")
    
    col1, col2 = st.columns(2)
    
    with col1:
        export_format = st.selectbox(
            "Select Format",
            ["CSV", "Excel (XLSX)", "JSON", "Parquet"],
            key="export_format_main"
        )
    
    with col2:
        include_index = st.checkbox("Include Index", value=False)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if export_format == "CSV":
        csv_data = df.to_csv(index=include_index)
        st.download_button(
            label="📥 Download CSV",
            data=csv_data,
            file_name=f"cleaned_data_{timestamp}.csv",
            mime="text/csv",
            use_container_width=True,
            type="primary"
        )
    
    elif export_format == "Excel (XLSX)":
        buffer = BytesIO()
        with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
            df.to_excel(writer, index=include_index, sheet_name='Cleaned Data')
        
        st.download_button(
            label="📥 Download Excel",
            data=buffer.getvalue(),
            file_name=f"cleaned_data_{timestamp}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
            type="primary"
        )
    
    elif export_format == "JSON":
        json_data = df.to_json(orient='records', indent=2)
        st.download_button(
            label="📥 Download JSON",
            data=json_data,
            file_name=f"cleaned_data_{timestamp}.json",
            mime="application/json",
            use_container_width=True,
            type="primary"
        )
    
    elif export_format == "Parquet":
        buffer = BytesIO()
        df.to_parquet(buffer, index=include_index)
        st.download_button(
            label="📥 Download Parquet",
            data=buffer.getvalue(),
            file_name=f"cleaned_data_{timestamp}.parquet",
            mime="application/octet-stream",
            use_container_width=True,
            type="primary"
        )
    
    # Preview
    st.markdown("---")
    st.markdown("**Preview**")
    st.dataframe(df.head(10), use_container_width=True)


def render_reports_export(df_original: pd.DataFrame, df_cleaned: pd.DataFrame, comparison_df: pd.DataFrame):
    """Render reports export options"""
    st.markdown("#### Download Analysis Reports")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Comparison report
        st.markdown("**📊 Comparison Report**")
        csv_comparison = comparison_df.to_csv(index=False)
        st.download_button(
            label="Download Comparison",
            data=csv_comparison,
            file_name=f"comparison_report_{timestamp}.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    with col2:
        # Statistics report
        st.markdown("**📈 Statistics Report**")
        numeric_cols = df_cleaned.select_dtypes(include=['number']).columns
        if len(numeric_cols) > 0:
            stats_df = df_cleaned[numeric_cols].describe()
            csv_stats = stats_df.to_csv()
            st.download_button(
                label="Download Statistics",
                data=csv_stats,
                file_name=f"statistics_{timestamp}.csv",
                mime="text/csv",
                use_container_width=True
            )
        else:
            st.info("No numeric columns")
    
    # Additional reports
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Data types report
        dtypes_df = pd.DataFrame({
            'Column': df_cleaned.columns,
            'Type': df_cleaned.dtypes.astype(str),
            'Non-Null': df_cleaned.count().values,
            'Null': df_cleaned.isnull().sum().values
        })
        csv_dtypes = dtypes_df.to_csv(index=False)
        st.download_button(
            label="📋 Data Types",
            data=csv_dtypes,
            file_name=f"data_types_{timestamp}.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    with col2:
        # Missing values report
        missing_df = pd.DataFrame({
            'Column': df_cleaned.columns,
            'Missing': df_cleaned.isnull().sum().values,
            'Missing %': (df_cleaned.isnull().sum() / len(df_cleaned) * 100).round(2).values
        })
        csv_missing = missing_df.to_csv(index=False)
        st.download_button(
            label="❓ Missing Values",
            data=csv_missing,
            file_name=f"missing_values_{timestamp}.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    with col3:
        # Correlation report (if numeric columns exist)
        if len(numeric_cols) > 1:
            corr_df = df_cleaned[numeric_cols].corr()
            csv_corr = corr_df.to_csv()
            st.download_button(
                label="🔗 Correlation",
                data=csv_corr,
                file_name=f"correlation_{timestamp}.csv",
                mime="text/csv",
                use_container_width=True
            )
        else:
            st.info("Need 2+ numeric cols")


def render_visualizations_export():
    """Render visualizations export with plot selection"""
    st.markdown("#### 📈 Download Visualizations")
    
    # Get export plots from session state
    export_plots = st.session_state.get("export_plots")
    
    if not export_plots or len(export_plots) == 0:
        st.info("ℹ️ No visualizations available. Generate plots in the Visualization step first.")
        return
    
    st.success(f"✅ {len(export_plots)} visualization(s) available")
    
    # Determine file types
    png_plots = [(name, data) for name, data in export_plots if name.endswith('.png')]
    html_plots = [(name, data) for name, data in export_plots if name.endswith('.html')]
    
    if png_plots and html_plots:
        st.info(f"📊 Mixed formats: {len(png_plots)} PNG + {len(html_plots)} HTML files")
    elif png_plots:
        st.info(f"📊 {len(png_plots)} PNG file(s)")
    elif html_plots:
        st.info(f"📊 {len(html_plots)} HTML file(s)")
    
    # Selection method
    st.markdown("---")
    selection_mode = st.radio(
        "Export Mode",
        ["Export All Plots", "Select Specific Plots"],
        key="plot_export_mode",
        horizontal=True
    )
    
    if selection_mode == "Select Specific Plots":
        st.markdown("##### Choose plots to export:")
        
        # Create checkboxes for each plot
        selected_indices = []
        
        # Display in columns for better layout
        num_cols = min(3, len(export_plots))
        cols = st.columns(num_cols)
        
        for idx, (name, data) in enumerate(export_plots):
            col_idx = idx % num_cols
            with cols[col_idx]:
                # Create a nice display name
                display_name = name.replace('_', ' ').replace('.png', '').replace('.html', '').title()
                file_type = "PNG" if name.endswith('.png') else "HTML"
                
                is_selected = st.checkbox(
                    f"{display_name} ({file_type})",
                    value=True,
                    key=f"plot_select_{idx}"
                )
                
                if is_selected:
                    selected_indices.append(idx)
        
        # Filter plots based on selection
        plots_to_export = [(export_plots[i][0], export_plots[i][1]) for i in selected_indices]
        
        if not plots_to_export:
            st.warning("⚠️ Please select at least one plot to export")
            return
        
        st.info(f"📊 {len(plots_to_export)} plot(s) selected for export")
    
    else:
        # Export all
        plots_to_export = export_plots
    
    # Export options
    st.markdown("---")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if len(plots_to_export) == 1:
        # Single file download
        name, data = plots_to_export[0]
        mime_type = "image/png" if name.endswith('.png') else "text/html"
        
        st.download_button(
            label=f"⬇️ Download {name}",
            data=data,
            file_name=name,
            mime=mime_type,
            use_container_width=True,
            type="primary"
        )
    
    else:
        # Multiple files - create ZIP
        col1, col2 = st.columns(2)
        
        with col1:
            # Download as ZIP
            try:
                zip_buf = io.BytesIO()
                with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
                    for name, data in plots_to_export:
                        zf.writestr(name, data)
                zip_buf.seek(0)
                
                st.download_button(
                    label=f"⬇️ Download Selected Plots ({len(plots_to_export)} files as ZIP)",
                    data=zip_buf.getvalue(),
                    file_name=f"visualizations_{timestamp}.zip",
                    mime="application/zip",
                    use_container_width=True,
                    type="primary"
                )
            except Exception as e:
                st.error(f"Error creating ZIP: {str(e)}")
        
        with col2:
            # Show what's included
            st.markdown("**📋 Contents:**")
            for name, _ in plots_to_export:
                st.text(f"✓ {name}")
    
    # Format information
    st.markdown("---")
    st.markdown("**ℹ️ Export Information:**")
    
    if png_plots:
        st.markdown("""
        - **PNG files**: High-quality raster images (1200x800px, 2x scale)
        - Suitable for: Reports, presentations, documents
        - Can be edited in: Photoshop, GIMP, Paint
        """)
    
    if html_plots:
        st.markdown("""
        - **HTML files**: Interactive Plotly visualizations
        - Suitable for: Web pages, interactive reports
        - Open in: Any web browser
        - Note: Requires internet connection for Plotly.js library
        """)
        
        if not png_plots:
            st.info("💡 Tip: Install `kaleido` to export plots as PNG: `pip install -U kaleido`")


def render_package_export(df_original: pd.DataFrame, df_cleaned: pd.DataFrame, comparison_df: pd.DataFrame):
    """Render complete package export"""
    st.markdown("#### Download Complete Package")
    st.info("📦 Download all data and reports in a single Excel workbook")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Option to include visualizations note
    include_viz_note = st.checkbox(
        "Include note about visualizations",
        value=True,
        help="Add a sheet with information about downloading visualizations separately"
    )
    
    # Create Excel file with multiple sheets - MORE ROBUST VERSION
    try:
        buffer = BytesIO()
        
        # Use ExcelWriter with explicit save
        writer = pd.ExcelWriter(buffer, engine='openpyxl')
        
        # Sheet 1: Cleaned data
        df_cleaned.to_excel(writer, sheet_name='Cleaned Data', index=False)
        
        # Sheet 2: Original data (sample to avoid file size issues)
        sample_size = min(1000, len(df_original))
        df_original.head(sample_size).to_excel(writer, sheet_name='Original Data', index=False)
        
        # Sheet 3: Comparison
        comparison_df.to_excel(writer, sheet_name='Comparison', index=False)
        
        # Sheet 4: Statistics (only if numeric columns exist)
        numeric_cols = df_cleaned.select_dtypes(include=['number']).columns
        if len(numeric_cols) > 0:
            try:
                stats_df = df_cleaned[numeric_cols].describe()
                stats_df.to_excel(writer, sheet_name='Statistics')
            except Exception as e:
                st.warning(f"Could not create statistics sheet: {str(e)}")
        
        # Sheet 5: Data types
        try:
            dtypes_df = pd.DataFrame({
                'Column': df_cleaned.columns,
                'Type': df_cleaned.dtypes.astype(str),
                'Non-Null': df_cleaned.count().values,
                'Null': df_cleaned.isnull().sum().values
            })
            dtypes_df.to_excel(writer, sheet_name='Data Types', index=False)
        except Exception as e:
            st.warning(f"Could not create data types sheet: {str(e)}")
        
        # Sheet 6: Missing values
        try:
            missing_df = pd.DataFrame({
                'Column': df_cleaned.columns,
                'Missing': df_cleaned.isnull().sum().values,
                'Missing %': (df_cleaned.isnull().sum() / len(df_cleaned) * 100).round(2).values
            })
            missing_df.to_excel(writer, sheet_name='Missing Values', index=False)
        except Exception as e:
            st.warning(f"Could not create missing values sheet: {str(e)}")
        
        # Sheet 7: Visualizations note
        if include_viz_note:
            try:
                export_plots = st.session_state.get("export_plots", [])
                saved_plots = st.session_state.get("saved_plots", [])
                
                viz_info = [
                    ['Visualizations Information'],
                    [''],
                    ['Visualizations are available for download separately'],
                    [f'Total plots saved: {len(saved_plots)}'],
                    [f'Total plots ready for export: {len(export_plots)}'],
                    [''],
                    ['Go to the "Visualizations" tab to download plots'],
                    ['Plots can be exported as PNG or HTML files'],
                    [''],
                    ['Available Plots:']
                ]
                
                if saved_plots and len(saved_plots) > 0:
                    for name, _ in saved_plots:
                        viz_info.append([f'- {name}'])
                else:
                    viz_info.append(['No plots saved yet'])
                
                viz_note_df = pd.DataFrame(viz_info)
                viz_note_df.to_excel(writer, sheet_name='Viz Info', index=False, header=False)
            except Exception as e:
                st.warning(f"Could not create visualizations info sheet: {str(e)}")
        
        # CRITICAL: Explicitly save and close the writer
        writer.close()
        
        # Now get the buffer contents
        buffer.seek(0)
        excel_data = buffer.getvalue()
        
       
        # Verify the file has content
        if len(excel_data) < 1000:
            st.error("⚠️ File seems too small, something went wrong!")
            raise Exception("Generated file is suspiciously small")
        
        # Download button
        st.download_button(
            label="📥 Download Complete Package (Excel)",
            data=excel_data,
            file_name=f"dataflow_package_{timestamp}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
            type="primary"
        )
        
    except Exception as e:
        st.error(f"❌ Error creating Excel package: {str(e)}")
        st.error("Full error details:")
        import traceback
        st.code(traceback.format_exc())
        
        # Offer alternative: download cleaned data only
        st.markdown("---")
        st.warning("⚠️ Package creation failed. Download cleaned data separately:")
        
        try:
            csv_data = df_cleaned.to_csv(index=False)
            st.download_button(
                label="📄 Download Cleaned Data (CSV)",
                data=csv_data,
                file_name=f"cleaned_data_{timestamp}.csv",
                mime="text/csv",
                use_container_width=True
            )
        except:
            st.error("Could not create CSV either. Please try downloading from the 'Cleaned Data' tab.")
        
        return
    
    st.markdown("---")
    st.markdown("**📋 Package Contents:**")
    
    contents = [
        f"✅ Cleaned dataset ({len(df_cleaned):,} rows)",
        f"📊 Original data sample ({min(1000, len(df_original)):,} rows)",
        "📈 Comparison report",
    ]
    
    # Add optional contents
    if len(df_cleaned.select_dtypes(include=['number']).columns) > 0:
        contents.append("📢 Statistical summary")
    
    contents.extend([
        "📋 Data types information",
        "❓ Missing values analysis"
    ])
    
    if include_viz_note:
        export_plots = st.session_state.get("export_plots", [])
        saved_plots = st.session_state.get("saved_plots", [])
        if saved_plots and len(saved_plots) > 0:
            contents.append(f"📊 Visualization info ({len(saved_plots)} plots available)")
    
    for item in contents:
        st.markdown(f"- {item}")
    
    st.markdown("---")
    st.info("💡 **Tip**: Download visualizations separately from the 'Visualizations' tab for high-quality images")