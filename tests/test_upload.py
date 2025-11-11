"""
Unit tests for upload module
"""
import pytest
import pandas as pd
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.validators import (
    validate_file_type,
    validate_file_size,
    validate_dataframe
)
from utils.helpers import get_dataframe_info


class TestFileValidation:
    """Test file validation functions"""
    
    def test_validate_file_type_csv(self):
        """Test CSV file type validation"""
        assert validate_file_type("test.csv") == True
        assert validate_file_type("test.CSV") == True
    
    def test_validate_file_type_excel(self):
        """Test Excel file type validation"""
        assert validate_file_type("test.xlsx") == True
        assert validate_file_type("test.xls") == True
        assert validate_file_type("test.XLSX") == True
    
    def test_validate_file_type_invalid(self):
        """Test invalid file type"""
        assert validate_file_type("test.txt") == False
        assert validate_file_type("test.pdf") == False
        assert validate_file_type("test.doc") == False
    
    def test_validate_file_size_valid(self):
        """Test valid file size"""
        # 10 MB
        assert validate_file_size(10 * 1024 * 1024) == True
        
        # 100 MB
        assert validate_file_size(100 * 1024 * 1024) == True
    
    def test_validate_file_size_invalid(self):
        """Test invalid file size"""
        # 250 MB (exceeds 200 MB limit)
        assert validate_file_size(250 * 1024 * 1024) == False


class TestDataFrameValidation:
    """Test DataFrame validation functions"""
    
    def test_valid_dataframe(self):
        """Test valid DataFrame"""
        df = pd.DataFrame({
            'A': [1, 2, 3],
            'B': ['a', 'b', 'c'],
            'C': [1.1, 2.2, 3.3]
        })
        
        is_valid, issues = validate_dataframe(df)
        assert is_valid == True
        assert len(issues) == 0
    
    def test_empty_dataframe(self):
        """Test empty DataFrame"""
        df = pd.DataFrame()
        
        is_valid, issues = validate_dataframe(df)
        assert is_valid == False
        assert "empty" in issues[0].lower()
    
    def test_duplicate_columns(self):
        """Test DataFrame with duplicate column names"""
        df = pd.DataFrame([[1, 2], [3, 4]], columns=['A', 'A'])
        
        is_valid, issues = validate_dataframe(df)
        assert is_valid == False
        assert any("duplicate" in issue.lower() for issue in issues)
    
    def test_completely_empty_column(self):
        """Test DataFrame with completely empty column"""
        df = pd.DataFrame({
            'A': [1, 2, 3],
            'B': [None, None, None]
        })
        
        is_valid, issues = validate_dataframe(df)
        assert is_valid == False
        assert any("empty" in issue.lower() for issue in issues)


class TestDataFrameInfo:
    """Test DataFrame information extraction"""
    
    def test_get_dataframe_info_basic(self):
        """Test basic DataFrame info"""
        df = pd.DataFrame({
            'A': [1, 2, 3, 4, 5],
            'B': ['a', 'b', 'c', 'd', 'e'],
            'C': [1.1, 2.2, None, 4.4, 5.5]
        })
        
        info = get_dataframe_info(df)
        
        assert info['n_rows'] == 5
        assert info['n_columns'] == 3
        assert info['n_numeric'] == 2
        assert info['n_categorical'] == 1
        assert info['total_missing'] == 1
    
    def test_get_dataframe_info_with_duplicates(self):
        """Test DataFrame info with duplicates"""
        df = pd.DataFrame({
            'A': [1, 2, 2, 3],
            'B': ['a', 'b', 'b', 'c']
        })
        
        info = get_dataframe_info(df)
        
        assert info['total_duplicates'] == 1
    
    def test_get_dataframe_info_numeric_only(self):
        """Test DataFrame with only numeric columns"""
        df = pd.DataFrame({
            'A': [1, 2, 3],
            'B': [4.5, 5.6, 6.7],
            'C': [7, 8, 9]
        })
        
        info = get_dataframe_info(df)
        
        assert info['n_numeric'] == 3
        assert info['n_categorical'] == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])