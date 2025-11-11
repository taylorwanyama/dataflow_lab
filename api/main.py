"""
FastAPI backend for DataFlow Lab
Provides RESTful API endpoints for data processing
"""
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from typing import List, Optional, Dict, Any
import pandas as pd
import numpy as np
import io
from datetime import datetime, timedelta
from jose import JWTError, jwt
from passlib.context import CryptContext
from pydantic import BaseModel
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config.settings import SECRET_KEY, ALGORITHM, ACCESS_TOKEN_EXPIRE_MINUTES
from modules.inspection import (
    inspect_missing_values,
    inspect_duplicates,
    inspect_data_types,
    inspect_outliers
)
from modules.cleaning import (
    handle_missing_values,
    remove_duplicates,
    convert_data_types,
    handle_outliers
)
from modules.analysis import (
    calculate_descriptive_stats,
    calculate_correlation_matrix
)

# Initialize FastAPI app
app = FastAPI(
    title="DataFlow Lab API",
    description="REST API for data cleaning and analysis",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security - Initialize password context
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
security = HTTPBearer()

# In-memory storage (replace with database in production)
# FIXED: Pre-hash the password separately to avoid initialization error
def get_users_db():
    """Initialize users database with hashed passwords"""
    return {
        "admin": {
            "username": "admin",
            "hashed_password": "$2b$12$LQv3c1yqBWVHxkd0LHAkCOYz6TtxMQJqhN8/LewY5GyYvXvGvqK9G",  # admin123
            "email": "admin@dataflow.com"
        }
    }

users_db = get_users_db()

# Temporary data storage
data_store: Dict[str, pd.DataFrame] = {}


# Pydantic Models
class Token(BaseModel):
    access_token: str
    token_type: str


class UserLogin(BaseModel):
    username: str
    password: str


class CleaningRequest(BaseModel):
    session_id: str
    columns: List[str]
    method: str
    parameters: Optional[Dict[str, Any]] = {}


class AnalysisRequest(BaseModel):
    session_id: str
    columns: Optional[List[str]] = None
    analysis_type: str
    parameters: Optional[Dict[str, Any]] = {}


# Authentication Functions
def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)


def create_access_token(data: dict) -> str:
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt


def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    try:
        token = credentials.credentials
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED)
        return username
    except JWTError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED)


# Helper Functions
def load_dataframe_from_file(file: UploadFile) -> pd.DataFrame:
    """Load DataFrame from uploaded file"""
    content = file.file.read()
    
    if file.filename.endswith('.csv'):
        return pd.read_csv(io.BytesIO(content))
    elif file.filename.endswith(('.xlsx', '.xls')):
        return pd.read_excel(io.BytesIO(content))
    else:
        raise HTTPException(status_code=400, detail="Unsupported file format")


def convert_df_to_json_serializable(df: pd.DataFrame) -> Dict:
    """Convert DataFrame to JSON-serializable format"""
    # Replace NaN with None for JSON serialization
    df_clean = df.replace({np.nan: None})
    return {
        "columns": df.columns.tolist(),
        "data": df_clean.to_dict(orient='records'),
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict()
    }


# API Endpoints

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "DataFlow Lab API",
        "version": "1.0.0",
        "status": "active"
    }


@app.post("/auth/login", response_model=Token)
async def login(user: UserLogin):
    """User login endpoint"""
    user_dict = users_db.get(user.username)
    
    if not user_dict or not verify_password(user.password, user_dict["hashed_password"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password"
        )
    
    access_token = create_access_token(data={"sub": user.username})
    return {"access_token": access_token, "token_type": "bearer"}


@app.post("/data/upload")
async def upload_data(
    file: UploadFile = File(...),
    username: str = Depends(verify_token)
):
    """Upload and process data file"""
    try:
        df = load_dataframe_from_file(file)
        
        # Generate session ID
        session_id = f"{username}_{datetime.now().strftime('%Y%m%d%H%M%S')}"
        
        # Store DataFrame
        data_store[session_id] = df
        
        # Get basic info
        info = {
            "session_id": session_id,
            "filename": file.filename,
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": df.columns.tolist(),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "missing_values": int(df.isnull().sum().sum()),
            "duplicates": int(df.duplicated().sum()),
            "memory_usage_mb": float(df.memory_usage(deep=True).sum() / 1024**2)
        }
        
        return JSONResponse(content=info)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/data/preview/{session_id}")
async def get_data_preview(
    session_id: str,
    rows: int = 10,
    username: str = Depends(verify_token)
):
    """Get data preview"""
    if session_id not in data_store:
        raise HTTPException(status_code=404, detail="Session not found")
    
    df = data_store[session_id]
    preview_df = df.head(rows)
    
    return JSONResponse(content=convert_df_to_json_serializable(preview_df))


@app.post("/data/inspect/missing")
async def inspect_missing(
    request: AnalysisRequest,
    username: str = Depends(verify_token)
):
    """Inspect missing values"""
    if request.session_id not in data_store:
        raise HTTPException(status_code=404, detail="Session not found")
    
    df = data_store[request.session_id]
    result = inspect_missing_values(df)
    
    # Convert summary to dict
    if not result['summary'].empty:
        result['summary'] = result['summary'].to_dict(orient='records')
    else:
        result['summary'] = []
    
    return JSONResponse(content=result)


@app.post("/data/inspect/duplicates")
async def inspect_dupes(
    request: AnalysisRequest,
    username: str = Depends(verify_token)
):
    """Inspect duplicate rows"""
    if request.session_id not in data_store:
        raise HTTPException(status_code=404, detail="Session not found")
    
    df = data_store[request.session_id]
    result = inspect_duplicates(df)
    
    return JSONResponse(content=result)


@app.post("/data/inspect/outliers")
async def inspect_outliers_endpoint(
    request: AnalysisRequest,
    username: str = Depends(verify_token)
):
    """Inspect outliers"""
    if request.session_id not in data_store:
        raise HTTPException(status_code=404, detail="Session not found")
    
    df = data_store[request.session_id]
    method = request.parameters.get('method', 'IQR') if request.parameters else 'IQR'
    result = inspect_outliers(df, method)
    
    # Convert summary DataFrame to dict if not empty
    if not result['outlier_summary'].empty:
        result['outlier_summary'] = result['outlier_summary'].to_dict(orient='records')
    else:
        result['outlier_summary'] = []
    
    return JSONResponse(content=result)


@app.post("/data/clean/missing")
async def clean_missing(
    request: CleaningRequest,
    username: str = Depends(verify_token)
):
    """Handle missing values"""
    if request.session_id not in data_store:
        raise HTTPException(status_code=404, detail="Session not found")
    
    df = data_store[request.session_id]
    df_cleaned = handle_missing_values(df, request.columns, request.method)
    
    # Update stored DataFrame
    data_store[request.session_id] = df_cleaned
    
    return JSONResponse(content={
        "status": "success",
        "rows_affected": len(df) - len(df_cleaned),
        "missing_before": int(df[request.columns].isnull().sum().sum()),
        "missing_after": int(df_cleaned[request.columns].isnull().sum().sum())
    })


@app.post("/data/clean/duplicates")
async def clean_duplicates(
    request: CleaningRequest,
    username: str = Depends(verify_token)
):
    """Remove duplicate rows"""
    if request.session_id not in data_store:
        raise HTTPException(status_code=404, detail="Session not found")
    
    df = data_store[request.session_id]
    strategy = request.parameters.get('strategy', 'keep_first')
    df_cleaned = remove_duplicates(df, strategy)
    
    # Update stored DataFrame
    data_store[request.session_id] = df_cleaned
    
    return JSONResponse(content={
        "status": "success",
        "rows_removed": len(df) - len(df_cleaned),
        "rows_remaining": len(df_cleaned)
    })


@app.post("/data/analysis/stats")
async def get_statistics(
    request: AnalysisRequest,
    username: str = Depends(verify_token)
):
    """Get descriptive statistics"""
    if request.session_id not in data_store:
        raise HTTPException(status_code=404, detail="Session not found")
    
    df = data_store[request.session_id]
    stats_df = calculate_descriptive_stats(df)
    
    if stats_df.empty:
        return JSONResponse(content={"stats": []})
    
    return JSONResponse(content={
        "stats": stats_df.to_dict(orient='index')
    })


@app.post("/data/analysis/correlation")
async def get_correlation(
    request: AnalysisRequest,
    username: str = Depends(verify_token)
):
    """Get correlation matrix"""
    if request.session_id not in data_store:
        raise HTTPException(status_code=404, detail="Session not found")
    
    df = data_store[request.session_id]
    method = request.parameters.get('method', 'pearson') if request.parameters else 'pearson'
    
    corr_matrix = calculate_correlation_matrix(df, method)
    
    if corr_matrix.empty:
        return JSONResponse(content={"correlation": []})
    
    return JSONResponse(content={
        "correlation": corr_matrix.to_dict(),
        "columns": corr_matrix.columns.tolist()
    })


@app.get("/data/download/{session_id}")
async def download_data(
    session_id: str,
    format: str = "csv",
    username: str = Depends(verify_token)
):
    """Download cleaned data"""
    if session_id not in data_store:
        raise HTTPException(status_code=404, detail="Session not found")
    
    df = data_store[session_id]
    
    if format == "csv":
        output = io.StringIO()
        df.to_csv(output, index=False)
        output.seek(0)
        
        return StreamingResponse(
            iter([output.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename=cleaned_data.csv"}
        )
    
    elif format == "excel":
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer, index=False)
        output.seek(0)
        
        return StreamingResponse(
            output,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f"attachment; filename=cleaned_data.xlsx"}
        )
    
    else:
        raise HTTPException(status_code=400, detail="Unsupported format")


@app.delete("/data/session/{session_id}")
async def delete_session(
    session_id: str,
    username: str = Depends(verify_token)
):
    """Delete data session"""
    if session_id in data_store:
        del data_store[session_id]
        return JSONResponse(content={"status": "success", "message": "Session deleted"})
    
    raise HTTPException(status_code=404, detail="Session not found")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)