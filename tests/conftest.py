import pytest
import pandas as pd
from pathlib import Path
import tempfile
import os


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "id":       ["1", "2", "3", "4", "5"],
        "question": [
            "What is gradient descent?",
            "Explain backpropagation.",
            "What is a neural network?",
            "How does dropout work?",
            "What is batch normalization?",
        ],
        "topic": ["ML", "ML", "DL", "DL", "DL"],
    })


@pytest.fixture
def sample_schema():
    return {"is_valid": "bool", "score": "int", "label": "string"}


@pytest.fixture
def tmp_output_path(tmp_path):
    return tmp_path / "output.csv"
