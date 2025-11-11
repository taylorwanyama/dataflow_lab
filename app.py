# app.py
"""
DataFlow Lab - Streamlit Application (restructured)
Pages: Upload -> Inspection -> Analysis -> Cleaning -> Visualization -> Export

Notes:
- Keeps modules separate (modules.upload, modules.inspection, etc.)
- Visualization section accepts an optional color parameter and may return a dict:
    {
        "figures": [matplotlib_fig_or_plotly_fig, ...],  # optional
        "meta": {...}                                     # optional
    }
  If your modules.visualization.render_visualization_section doesn't return figs yet,
  this app will still function (export buttons will be disabled).
"""

import io
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

# Define the assets directory
ASSETS_DIR = Path(__file__).parent / "assets"

# add project root to path so modules import works (keeps your structure)
sys.path.insert(0, str(Path(__file__).parent))

# local imports (keep your existing modules/files)
from config.settings import ASSETS_DIR
from modules.upload import render_upload_section, load_sample_dataset
from modules.inspection import render_inspection_section
from modules.cleaning import render_cleaning_section
from modules.analysis import render_analysis_section
from modules.visualization import render_visualization_section
from modules.export import render_export_section
from utils.helpers import get_base64_image, get_dataframe_info

# ---------------------------
# Page config + basic CSS
# ---------------------------
st.set_page_config(page_title="DataFlow Lab", page_icon="📊", layout="wide", initial_sidebar_state="expanded")

# Keep CSS but slightly trimmed for maintainability
st.markdown(
    """
    <style>
      .main-header { font-size: 2.2rem; font-weight:700; color:#0d47a1; margin:0;}
      .sub-header { color:#666; margin-bottom:1rem;}
      .step-indicator { background: linear-gradient(90deg,#1f77b4,#89CFF0); color:white; padding:8px 12px; border-radius:8px; text-align:center; margin:8px 0; }
      .logo-container { text-align:center; padding: 12px 0; }
      #MainMenu, footer {visibility: hidden;}
      .stButton>button { border-radius:8px; }
      hr { border-top:1px solid #eee; margin:1rem 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------
# Helper utilities
# ---------------------------
def initialize_session_state():
    """Initialize required session state keys with safe defaults."""
    defaults = {
        "authenticated": False,
        "username": None,
        "df_original": None,
        "df_cleaned": None,
        "current_step": 1,
        "filename": None,
        # visualization color & plots
        "viz_color": "#1f77b4",
        "viz_return": None,  # will store the dict returned from visualization module (optionally contains figures)
        "export_plots": None,  # cached binary plots for export
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def render_logo_and_header():
    """Render header with logo (falls back to text if missing)."""
    logo_path = ASSETS_DIR / "saas_logo.png"
    base64_logo = get_base64_image(logo_path) if logo_path.exists() else None
    if base64_logo:
        st.markdown(
            f"""
            <div style="display:flex; align-items:center; gap:14px;">
                <img src='data:image/png;base64,{base64_logo}' width='36' style='border-radius:6px'/>
                <div>
                    <div class="main-header">DataFlow Lab</div>
                    <div class="sub-header">Data Inspection • Cleaning • Visualization</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown('<div class="main-header">DataFlow Lab</div><div class="sub-header">Data Inspection • Cleaning • Visualization</div>', unsafe_allow_html=True)


# ---------------------------
# Authentication
# ---------------------------
def render_login():
    """Modern centered login page - exact replica of the design."""
    
    # Hide Streamlit's default elements for clean login page
    st.markdown("""
        <style>
            /* Hide Streamlit branding and padding */
            #MainMenu {visibility: hidden;}
            footer {visibility: hidden;}
            header {visibility: hidden;}
            .block-container {
                padding: 0 !important;
                max-width: 100% !important;
            }
            
            /* Full page background */
            .stApp {
                background: #e8eaf6;
            }
            
            /* Hide all default Streamlit elements */
            div[data-testid="stVerticalBlock"] > div:first-child {
                gap: 0;
            }
            
            /* Input field styling - exact match */
            .stTextInput > div > div > input {
                border-radius: 8px;
                border: 1px solid #d9d9d9;
                padding: 0.65rem 1rem;
                font-size: 0.95rem;
                background: white;
                color: #000;
            }
            
            .stTextInput > label {
                display: none;
            }
            
            .stTextInput > div > div > input::placeholder {
                color: #8c8c8c;
            }
            
            .stTextInput > div > div > input:focus {
                border-color: #1890ff;
                box-shadow: 0 0 0 2px rgba(24, 144, 255, 0.1);
                outline: none;
            }
            
            /* Button styling - exact blue */
            .stButton > button {
                width: 100%;
                background: #1890ff !important;
                color: white !important;
                border: none !important;
                border-radius: 8px;
                padding: 0.65rem;
                font-size: 1rem;
                font-weight: 500;
                cursor: pointer;
                transition: all 0.3s;
                margin-top: 0.5rem;
                height: 44px;
            }
            
            .stButton > button:hover {
                background: #40a9ff !important;
                box-shadow: 0 2px 8px rgba(24, 144, 255, 0.3);
            }
            
            /* Form spacing */
            .stForm {
                border: none !important;
                padding: 0 !important;
            }
            
            /* Remove form border */
            [data-testid="stForm"] {
                border: none !important;
                background: transparent !important;
            }
        </style>
    """, unsafe_allow_html=True)
    
    # Create the exact centered layout
    st.markdown("<div style='min-height: 100vh; display: flex; align-items: center; justify-content: center;'>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 1.2, 1])
    
    with col2:
        # White card container
        st.markdown("""
            <div style='
                background: white;
                padding: 3rem 2.5rem 2.5rem 2.5rem;
                border-radius: 16px;
                box-shadow: 0 4px 24px rgba(0, 0, 0, 0.08);
                text-align: center;
            '>
        """, unsafe_allow_html=True)
        
        # Logo and Title (in one line)
        logo_path = ASSETS_DIR / "saas_logo.png"
        if logo_path.exists():
            # Use the actual logo image
            st.markdown("""
                <div style='display: flex; align-items: center; justify-content: center; gap: 12px; margin-bottom: 2.5rem;'>
            """, unsafe_allow_html=True)
            
            col_logo, col_title = st.columns([1, 4])
            with col_logo:
                st.image(str(logo_path), width=56)
            with col_title:
                st.markdown("""
                    <div style='font-size: 2rem; font-weight: 600; color: #000; text-align: left; line-height: 56px;'>
                        DataFlow Lab
                    </div>
                """, unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            # Fallback with icon
            st.markdown("""
                <div style='display: flex; align-items: center; justify-content: center; gap: 12px; margin-bottom: 2.5rem;'>
                    <svg width="56" height="56" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
                        <rect width="64" height="64" rx="12" fill="url(#blue-gradient)"/>
                        <path d="M32 16L20 26V38L32 48L44 38V26L32 16Z" fill="white" opacity="0.9"/>
                        <path d="M32 22L26 27V37L32 42L38 37V27L32 22Z" fill="white"/>
                        <defs>
                            <linearGradient id="blue-gradient" x1="0" y1="0" x2="64" y2="64">
                                <stop offset="0%" stop-color="#1890ff"/>
                                <stop offset="100%" stop-color="#096dd9"/>
                            </linearGradient>
                        </defs>
                    </svg>
                    <div style='font-size: 2rem; font-weight: 600; color: #000;'>
                        DataFlow Lab
                    </div>
                </div>
            """, unsafe_allow_html=True)
        
        # Spacer
        st.markdown("<div style='margin: 1.5rem 0;'></div>", unsafe_allow_html=True)
        
        # Login form
        with st.form("login_form", clear_on_submit=False):
            username = st.text_input(
                "username", 
                placeholder="Email or username",
                key="login_username"
            )
            
            st.markdown("<div style='margin: 0.75rem 0;'></div>", unsafe_allow_html=True)
            
            password = st.text_input(
                "password",
                type="password", 
                placeholder="Password",
                key="login_password"
            )
            
            st.markdown("<div style='margin: 1rem 0;'></div>", unsafe_allow_html=True)
            
            submitted = st.form_submit_button("Log In")
            
            if submitted:
                # Validate credentials
                if username == "admin" and password == "admin123":
                    st.session_state.authenticated = True
                    st.session_state.username = username
                    st.rerun()
                else:
                    st.markdown("<div style='margin-top: 0.5rem;'></div>", unsafe_allow_html=True)
                    st.error("❌ Invalid credentials. Use username: admin, password: admin123")
        
        # Additional links
        st.markdown("""
            <div style='
                display: flex;
                justify-content: space-between;
                margin-top: 1.25rem;
                padding: 0 0.25rem;
            '>
                <a href='#' style='
                    color: #1890ff;
                    text-decoration: none;
                    font-size: 0.9rem;
                    font-weight: 400;
                ' onclick='return false;'>Create Account</a>
                <a href='#' style='
                    color: #000;
                    text-decoration: none;
                    font-size: 0.9rem;
                    font-weight: 400;
                ' onclick='return false;'>Forgot Password</a>
            </div>
        """, unsafe_allow_html=True)
        
        # Close card
        st.markdown("</div>", unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)
# ---------------------------
# Sidebar (navigation + dataset info)
# ---------------------------
def render_sidebar():
    # Add dark theme CSS for sidebar
    st.markdown("""
        <style>
            /* Dark sidebar background */
            [data-testid="stSidebar"] {
                background-color: #1a1a1a;
            }
            
            /* Sidebar content text color */
            [data-testid="stSidebar"] * {
                color: #e0e0e0 !important;
            }
            
            /* Sidebar headers */
            [data-testid="stSidebar"] h3 {
                color: #ffffff !important;
                font-weight: 600;
            }
            
            /* Sidebar dividers */
            [data-testid="stSidebar"] hr {
                border-color: #333333 !important;
            }
            
            /* Sidebar buttons */
            [data-testid="stSidebar"] button {
                background-color: #2d2d2d !important;
                color: #e0e0e0 !important;
                border: 1px solid #404040 !important;
                border-radius: 6px;
            }
            
            [data-testid="stSidebar"] button:hover {
                background-color: #3d3d3d !important;
                border-color: #1890ff !important;
            }
            
            /* Active step indicator */
            .step-indicator {
                background: linear-gradient(90deg, #1890ff 0%, #096dd9 100%);
                color: white !important;
                padding: 0.6rem 1rem;
                border-radius: 6px;
                font-weight: 500;
                margin-bottom: 0.5rem;
                text-align: left;
            }
            
            /* Metrics styling */
            [data-testid="stSidebar"] [data-testid="stMetric"] {
                background-color: #2d2d2d;
                padding: 0.75rem;
                border-radius: 6px;
                border: 1px solid #404040;
            }
            
            [data-testid="stSidebar"] [data-testid="stMetricLabel"] {
                color: #a0a0a0 !important;
                font-size: 0.85rem;
            }
            
            [data-testid="stSidebar"] [data-testid="stMetricValue"] {
                color: #ffffff !important;
                font-size: 1.5rem;
                font-weight: 600;
            }
            
            /* Caption text */
            [data-testid="stSidebar"] .stCaption {
                color: #a0a0a0 !important;
            }
            
            /* Image/logo styling */
            [data-testid="stSidebar"] img {
                filter: brightness(0.95);
            }
            
            /* Markdown text */
            [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
                color: #e0e0e0 !important;
            }
            
            /* Strong/bold text */
            [data-testid="stSidebar"] strong {
                color: #ffffff !important;
            }
        </style>
    """, unsafe_allow_html=True)
    
    with st.sidebar:
        # logo - with multiple fallback options
        try:
            # Option 1: Try ASSETS_DIR if defined
            logo_path = ASSETS_DIR / "saas_logo.png"
            if logo_path.exists():
                st.image(str(logo_path), width=160)
            else:
                # Option 2: Try relative path
                if Path("assets/saas_logo.png").exists():
                    st.image("assets/saas_logo.png", width=160)
                # Option 3: Try from root
                elif Path("saas_logo.png").exists():
                    st.image("saas_logo.png", width=160)
                else:
                    # Fallback: Show text logo
                    st.markdown("## 🔬 DataFlow Lab")
        except:
            # Final fallback if ASSETS_DIR not defined
            st.markdown("## 🔬 DataFlow Lab")

        st.divider()

        st.markdown(f"**User:** {st.session_state.username or '—'}")
        if st.button("Logout", use_container_width=True, key="logout"):
            # clear session data on logout
            keys_to_clear = ["authenticated", "username", "df_original", "df_cleaned", "filename", "viz_return", "export_plots"]
            for k in keys_to_clear:
                if k in st.session_state:
                    del st.session_state[k]
            st.rerun()

        st.divider()

        # Workflow navigation
        st.markdown("### Workflow")
        steps = [
            (1, "Upload Data"),
            (2, "Data Inspection"),
            (3, "Data Cleaning"),
            (4, "Data Analysis"),
            (5, "Visualization"),
            (6, "Export"),
        ]
        for step_num, step_label in steps:
            if st.session_state.current_step == step_num:
                st.markdown(f'<div class="step-indicator">🔹 {step_num} • {step_label}</div>', unsafe_allow_html=True)
            else:
                if st.button(f"{step_num} • {step_label}", key=f"goto_{step_num}", use_container_width=True):
                    # only allow navigation if we have a dataset (except step 1)
                    if step_num == 1 or st.session_state.get("df_original") is not None:
                        st.session_state.current_step = step_num
                        st.rerun()
                    else:
                        st.warning("Please upload a dataset first.")

        st.divider()

        # Dataset quick info
        if st.session_state.df_original is not None:
            st.markdown("### Current Dataset")
            df = st.session_state.df_cleaned if st.session_state.df_cleaned is not None else st.session_state.df_original
            st.metric("Rows", f"{len(df):,}")
            st.metric("Columns", len(df.columns))
            st.metric("Missing", f"{df.isnull().sum().sum():,}")
            if st.session_state.filename:
                st.caption(f"📁 {st.session_state.filename}")
# ---------------------------
# Step renderers (high-level, orchestrating per-page modules)
# ---------------------------
def step_upload():
    st.markdown('<div class="step-indicator">1️⃣ Upload Data</div>', unsafe_allow_html=True)
    df = render_upload_section()  # expected: returns a pandas.DataFrame or None
    if df is not None:
        st.session_state.df_original = df.copy()
        st.session_state.df_cleaned = df.copy()
        # if your upload module sets uploaded filename, keep that. fallback:
        st.session_state.filename = st.session_state.get("uploaded_filename", st.session_state.filename or "dataset.csv")
        if st.button("Continue to Inspection →", type="primary"):
            st.session_state.current_step = 2
            st.experimental_rerun()
    
def step_inspection():
    st.markdown('<div class="step-indicator">2️⃣ Data Inspection</div>', unsafe_allow_html=True)
    df = st.session_state.df_cleaned if st.session_state.df_cleaned is not None else st.session_state.df_original
    render_inspection_section(df)
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col1:
        if st.button("← Back to Upload"):
            st.session_state.current_step = 1
            st.experimental_rerun()
    with col3:
        if st.button("Continue to Cleaning →", type="primary"):
            st.session_state.current_step = 3
            st.experimental_rerun()


def step_cleaning():
    st.markdown('<div class="step-indicator">3️⃣ Data Cleaning</div>', unsafe_allow_html=True)
    df = st.session_state.df_cleaned if st.session_state.df_cleaned is not None else st.session_state.df_original
    # expected: render_cleaning_section returns the cleaned df (or sets session_state internally)
    result = render_cleaning_section(df)
    # Accept either the returned df or an update in session state
    if isinstance(result, pd.DataFrame):
        st.session_state.df_cleaned = result.copy()
    elif st.session_state.get("df_cleaned") is None and result is None:
        # nothing returned - keep previous value
        pass

    st.markdown("---")
    col1, _, col3 = st.columns([1, 2, 1])
    with col1:
        if st.button("← Back to Inspection"):
            st.session_state.current_step = 2
            st.experimental_rerun()
    with col3:
        if st.button("Continue to Analysis →", type="primary"):
            st.session_state.current_step = 4
            st.experimental_rerun()

def step_analysis():
    st.markdown('<div class="step-indicator">4️⃣ Data Analysis</div>', unsafe_allow_html=True)
    df = st.session_state.df_cleaned if st.session_state.df_cleaned is not None else st.session_state.df_original
    render_analysis_section(df)
    st.markdown("---")
    col1, _, col3 = st.columns([1, 2, 1])
    with col1:
        if st.button("← Back to Cleaning"):
            st.session_state.current_step = 2
            st.experimental_rerun()
    with col3:
        if st.button("Continue to Visualization →", type="primary"):
            st.session_state.current_step = 5
            st.experimental_rerun()




# Replace the step_visualization function in app.py with this updated version

def step_visualization():
    st.markdown('<div class="step-indicator">5️⃣ Visualization</div>', unsafe_allow_html=True)
    df = st.session_state.df_cleaned if st.session_state.df_cleaned is not None else st.session_state.df_original

    # color picker control stored in session (so export uses the same color)
    col1, col2 = st.columns([3, 1])
    with col2:
        viz_color = st.color_picker("Choose color", value=st.session_state.get("viz_color", "#1f77b4"), key="viz_color")

    with col1:
        st.info("💡 Tip: Pick a color, then interact with visualizations. They will use your chosen color!")

    # Call the visualization module. We pass color as argument if supported.
    viz_return = render_visualization_section(df, color=st.session_state.viz_color)
    # Save whatever it returns (defensive)
    st.session_state.viz_return = viz_return if isinstance(viz_return, dict) else None

    # Check if kaleido is available (do this ONCE at the start)
    kaleido_available = False
    try:
        import kaleido
        kaleido_available = True
    except ImportError:
        pass
    
    # If kaleido is not available, show a one-time warning
    if not kaleido_available and st.session_state.viz_return and "figures" in st.session_state.viz_return:
        st.warning("⚠️ **Kaleido not installed**: Plots will be exported as interactive HTML files instead of PNG. To export as PNG, install kaleido: `pip install -U kaleido`")

    # If module provided figures list, cache binary PNGs for export
    if st.session_state.viz_return and "figures" in st.session_state.viz_return:
        figs = st.session_state.viz_return["figures"]
        
        if figs and len(figs) > 0:
            binary_plots = []
            
            with st.spinner("Preparing plots for export..."):
                for idx, fig in enumerate(figs):
                    try:
                        buf = io.BytesIO()
                        
                        # Check if it's a Plotly figure
                        if hasattr(fig, 'write_image') or 'plotly' in str(type(fig)):
                            if kaleido_available:
                                try:
                                    # Use kaleido to export
                                    import plotly.io as pio
                                    png_bytes = pio.to_image(fig, format="png", width=1200, height=800, scale=2, engine="kaleido")
                                    buf.write(png_bytes)
                                    buf.seek(0)
                                    binary_plots.append((f"plot_{idx + 1}.png", buf.read()))
                                except Exception as plotly_error:
                                    # Even with kaleido, export might fail - fallback to HTML
                                    try:
                                        html_str = fig.to_html(include_plotlyjs='cdn')
                                        html_bytes = html_str.encode('utf-8')
                                        binary_plots.append((f"plot_{idx + 1}.html", html_bytes))
                                    except:
                                        continue
                            else:
                                # No kaleido - export as HTML
                                try:
                                    html_str = fig.to_html(include_plotlyjs='cdn')
                                    html_bytes = html_str.encode('utf-8')
                                    binary_plots.append((f"plot_{idx + 1}.html", html_bytes))
                                except Exception as html_error:
                                    continue
                        
                        # Check if it's a Matplotlib figure
                        elif hasattr(fig, 'savefig'):
                            try:
                                fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
                                buf.seek(0)
                                binary_plots.append((f"plot_{idx + 1}.png", buf.read()))
                            except Exception as mpl_error:
                                continue
                        else:
                            continue
                            
                    except Exception as e:
                        continue
            
            st.session_state.export_plots = binary_plots if binary_plots else None
            
            if binary_plots:
                # Count PNG vs HTML files
                png_count = sum(1 for name, _ in binary_plots if name.endswith('.png'))
                html_count = sum(1 for name, _ in binary_plots if name.endswith('.html'))
                
                if png_count > 0 and html_count == 0:
                    st.success(f"✅ {png_count} plot(s) ready for export as PNG!")
                elif html_count > 0 and png_count == 0:
                    st.info(f"ℹ️ {html_count} plot(s) exported as interactive HTML files")
                elif png_count > 0 and html_count > 0:
                    st.success(f"✅ {png_count} PNG + {html_count} HTML plot(s) ready for export!")
        else:
            st.session_state.export_plots = None
    else:
        st.session_state.export_plots = None

    st.markdown("---")
    col1, _, col3 = st.columns([1, 2, 1])
    with col1:
        if st.button("← Back to Analysis"):
            st.session_state.current_step = 4
            st.experimental_rerun()
    with col3:
        if st.button("Continue to Export →", type="primary"):
            st.session_state.current_step = 6
            st.experimental_rerun()

def step_export():
    st.markdown('<div class="step-indicator">6️⃣ Export</div>', unsafe_allow_html=True)
    df_original = st.session_state.df_original
    df_cleaned = st.session_state.df_cleaned if st.session_state.df_cleaned is not None else df_original

    # Call export renderer (keeps modular behavior). The module may create its own UI.
    render_export_section(df_original, df_cleaned)

    # Custom export buttons in addition to module's UI
    st.markdown("---")
    st.subheader("Quick Exports")

    col1, col2 = st.columns(2)
    with col1:
        # CSV download
        try:
            csv_buf = df_cleaned.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📄 Export as CSV", 
                data=csv_buf, 
                file_name="cleaned_data.csv", 
                mime="text/csv",
                use_container_width=True
            )
        except Exception as e:
            st.error(f"Error exporting CSV: {str(e)}")
            
    with col2:
        # XLSX download
        try:
            xlsx_io = io.BytesIO()
            with pd.ExcelWriter(xlsx_io, engine="openpyxl") as writer:
                df_cleaned.to_excel(writer, index=False, sheet_name="cleaned")
            xlsx_io.seek(0)
            st.download_button(
                "📊 Export as XLSX", 
                data=xlsx_io, 
                file_name="cleaned_data.xlsx", 
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )
        except Exception as e:
            st.error(f"Error exporting XLSX: {str(e)}")

    st.markdown("---")
    st.write("**Final Summary**")
    rows = len(df_cleaned) if df_cleaned is not None else 0
    cols = len(df_cleaned.columns) if df_cleaned is not None else 0
    st.write(f"- Total Rows: **{rows:,}**")
    st.write(f"- Columns: **{cols}**")

    st.markdown("---")
    st.subheader("📊 Export Visualizations")
    
    # Plot export section (uses cached session_state.export_plots created in visualization)
    if st.session_state.get("export_plots") and len(st.session_state.export_plots) > 0:
        plots = st.session_state.export_plots
        
        st.info(f"📈 {len(plots)} visualization(s) available for download")
        
        if len(plots) == 1:
            # single plot: direct download
            try:
                name, data = plots[0]
                st.download_button(
                    "⬇️ Download Plot (PNG)", 
                    data=data, 
                    file_name=name, 
                    mime="image/png",
                    use_container_width=True
                )
            except Exception as e:
                st.error(f"Error preparing plot download: {str(e)}")
        else:
            # multiple: provide a zip
            try:
                zip_buf = io.BytesIO()
                with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
                    for name, data in plots:
                        zf.writestr(name, data)
                zip_buf.seek(0)
                st.download_button(
                    f"⬇️ Download All Plots ({len(plots)} files as ZIP)", 
                    data=zip_buf, 
                    file_name="plots.zip", 
                    mime="application/zip",
                    use_container_width=True
                )
            except Exception as e:
                st.error(f"Error creating plots ZIP: {str(e)}")
    else:
        st.info("ℹ️ No plots available for download. Generate visuals on the Visualization step to export plots.")

    st.markdown("---")
    col1, _, col3 = st.columns([1, 2, 1])
    with col1:
        if st.button("← Back to Visualization"):
            st.session_state.current_step = 5
            st.experimental_rerun()
    with col3:
        if st.button("🔄 Start New Analysis", type="primary"):
            # reset dataset but keep login
            for k in ["df_original", "df_cleaned", "filename", "viz_return", "export_plots"]:
                if k in st.session_state:
                    del st.session_state[k]
            st.session_state.current_step = 1
            st.experimental_rerun()
# ---------------------------
# Main app orchestration
# ---------------------------
def main():
    initialize_session_state()

    if not st.session_state.authenticated:
        render_login()
        return

    # Authenticated UI
    render_sidebar()  # renders logo + navigation + user info
    # Top header inside main content
    with st.container():
        render_logo_and_header()
        st.markdown("---")

    # Route to steps
    step_map = {
        1: step_upload,
        2: step_inspection,
        3: step_cleaning,
        4: step_analysis,
        5: step_visualization,
        6: step_export,
    }

    current = st.session_state.current_step
    # Defensive: force to 1 if no dataset and not on upload
    if current != 1 and st.session_state.df_original is None:
        st.warning("Please upload a dataset to continue.")
        st.session_state.current_step = 1
        st.experimental_rerun()
        return

    # Execute the current step
    step_func = step_map.get(current)
    if step_func:
        step_func()
    else:
        st.error("Invalid application state. Resetting.")
        st.session_state.current_step = 1
        st.experimental_rerun()


if __name__ == "__main__":
    main()
