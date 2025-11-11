"""
File Upload and Validation Module
Handles CSV and Excel file uploads with validation
"""

"""
File Upload and Validation Module
Handles CSV and Excel file uploads with validation
"""
import sys
import streamlit as st
import pandas as pd
from pathlib import Path
import os
from datetime import datetime

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import validation functions
from utils.validators import validate_file_type, validate_file_size, validate_dataframe

# Maximum file size (200MB)
MAX_FILE_SIZE = 200 * 1024 * 1024


def read_file(uploaded_file):
    """
    Read CSV or Excel file into pandas DataFrame
    
    Args:
        uploaded_file: Streamlit UploadedFile object
        
    Returns:
        pd.DataFrame or None if error occurs
    """
    try:
        file_extension = Path(uploaded_file.name).suffix.lower()
        
        if file_extension == '.csv':
            # Try different encodings
            try:
                df = pd.read_csv(uploaded_file, encoding='utf-8')
            except UnicodeDecodeError:
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file, encoding='latin-1')
        
        elif file_extension in ['.xlsx', '.xls']:
            df = pd.read_excel(uploaded_file, engine='openpyxl' if file_extension == '.xlsx' else 'xlrd')
        
        else:
            st.error(f"Unsupported file format: {file_extension}")
            return None
        
        # Basic validation
        if df.empty:
            st.error("The uploaded file is empty!")
            return None
        
        return df
    
    except Exception as e:
        st.error(f"Error reading file: {str(e)}")
        return None


def save_uploaded_file(uploaded_file, username="default"):
    """
    Save uploaded file to user's directory
    
    Args:
        uploaded_file: Streamlit UploadedFile object
        username: str, current user's username
        
    Returns:
        str: path to saved file
    """
    user_dir = Path(f"data/user_data/{username}/uploads")
    user_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate unique filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    original_name = Path(uploaded_file.name).stem
    extension = Path(uploaded_file.name).suffix
    filename = f"{original_name}_{timestamp}{extension}"
    
    filepath = user_dir / filename
    
    with open(filepath, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    return str(filepath)


def render_upload_section():
    """
    Render file upload section in Streamlit
    
    Returns:
        pd.DataFrame or None
    """
    st.markdown("### 📁 Upload Dataset")
    st.markdown("Upload your CSV or Excel file to begin data cleaning and analysis")
    
    uploaded_file = st.file_uploader(
        "Choose a CSV or Excel file",
        type=['csv', 'xlsx', 'xls'],
        help="Maximum file size: 200MB"
    )
    
    if uploaded_file:
        # Validate file type
        if not validate_file_type(uploaded_file.name):
            st.error("❌ Invalid file type. Please upload CSV or Excel files only.")
            return None
        
        # Check file size
        if not validate_file_size(uploaded_file.size):
            st.error(f"❌ File too large (max 200MB). Your file is {uploaded_file.size / (1024**2):.2f} MB")
            return None
        
        # Read file
        with st.spinner("Reading file..."):
            df = read_file(uploaded_file)
        
        if df is None:
            return None
        
        # Validate DataFrame
        is_valid, issues = validate_dataframe(df)
        if not is_valid:
            st.warning("⚠️ Data Quality Issues Detected:")
            for issue in issues:
                st.warning(f"  • {issue}")
            
            # Ask user if they want to proceed
            if not st.checkbox("Proceed anyway?", key="proceed_with_issues"):
                return None
        
        # Success - show file info
        st.success(f"✅ File loaded successfully: **{uploaded_file.name}**")
        st.session_state['uploaded_filename'] = uploaded_file.name
        
        # Save file (optional - you can disable this)
        try:
            username = st.session_state.get('username', 'demo_user')
            saved_path = save_uploaded_file(uploaded_file, username)
            st.caption(f"💾 Saved to: {saved_path}")
        except Exception as e:
            st.caption(f"⚠️ Could not save file: {str(e)}")
        
        # Display file statistics
        st.markdown("---")
        st.markdown("#### 📊 Dataset Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Rows", f"{len(df):,}")
        
        with col2:
            st.metric("Columns", len(df.columns))
        
        with col3:
            st.metric("Missing Values", f"{df.isnull().sum().sum():,}")
        
        with col4:
            st.metric("Duplicates", f"{df.duplicated().sum():,}")
        
        # Show preview
        st.markdown("---")
        st.markdown("#### 👀 Data Preview (First 10 Rows)")
        st.dataframe(df.head(10), use_container_width=True)
        
        # Show column info
        with st.expander("📋 Column Information"):
            col_info = pd.DataFrame({
                'Column': df.columns,
                'Type': df.dtypes.astype(str),
                'Non-Null Count': df.count().values,
                'Null Count': df.isnull().sum().values,
                'Unique Values': [df[col].nunique() for col in df.columns]
            })
            st.dataframe(col_info, hide_index=True, use_container_width=True)
        
        return df
    
    return None


def load_sample_dataset(filename: str):
    """
    Load sample dataset from data directory
    
    Args:
        filename: Name of the sample file
        
    Returns:
        pd.DataFrame or None
    """
    filepath = os.path.join("data", filename)
    
    if not os.path.exists(filepath):
        st.error(f"❌ Sample file not found: {filename}")
        st.info("💡 Make sure sample datasets are in the `data/` directory")
        return None
    
    try:
        if filename.endswith('.csv'):
            df = pd.read_csv(filepath)
        elif filename.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(filepath)
        else:
            st.error(f"❌ Unsupported sample file format: {filename}")
            return None
        
        st.success(f"✅ Loaded sample dataset: **{filename}**")
        
        # Display info
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Rows", f"{len(df):,}")
        with col2:
            st.metric("Columns", len(df.columns))
        with col3:
            st.metric("Size", f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        # Preview
        st.markdown("#### 👀 Preview")
        st.dataframe(df.head(5), use_container_width=True)
        
        return df
        
    except Exception as e:
        st.error(f"❌ Error loading sample dataset: {str(e)}")
        return None


def get_user_uploads(username):
    """
    Get list of user's uploaded files
    
    Args:
        username: str, current user's username
        
    Returns:
        list: list of file paths
    """
    user_dir = Path(f"data/user_data/{username}/uploads")
    if not user_dir.exists():
        return []
    
    return [str(f) for f in user_dir.glob("*") if f.is_file()]


def render_file_history(username):
    """
    Render user's upload history (optional feature)
    
    Args:
        username: Current user's username
    """
    st.markdown("### 📂 Your Upload History")
    
    files = get_user_uploads(username)
    
    if not files:
        st.info("No previous uploads found")
        return
    
    for filepath in files[-10:]:  # Show last 10 files
        filename = Path(filepath).name
        file_size = Path(filepath).stat().st_size / 1024**2  # MB
        
        col1, col2, col3 = st.columns([3, 1, 1])
        
        with col1:
            st.text(filename)
        
        with col2:
            st.text(f"{file_size:.2f} MB")
        
        with col3:
            if st.button("Load", key=f"load_{filename}"):
                try:
                    if filename.endswith('.csv'):
                        df = pd.read_csv(filepath)
                    else:
                        df = pd.read_excel(filepath)
                    
                    st.session_state['df_original'] = df
                    st.session_state['df_cleaned'] = df.copy()
                    st.session_state['filename'] = filename
                    st.success(f"✅ Loaded: {filename}")
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"Error loading file: {str(e)}")