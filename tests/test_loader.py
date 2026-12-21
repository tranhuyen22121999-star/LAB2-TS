import pandas as pd
import pytest

from src.data.loader import load_airpassengers, load_retail


def test_load_retail_normalizes_monthly_index(tmp_path):
    source = tmp_path / "retail.csv"
    source.write_text(
        '"date","value"\n1991-07-01,3.5\n1991-08-01,3.8\n',
        encoding="utf-8",
    )

    result = load_retail(source)

    assert result.index.equals(
        pd.date_range("1991-07-01", periods=2, freq="MS", name="date")
    )
    assert result.name == "retail_sales"
    assert result.tolist() == [3.5, 3.8]


def test_load_airpassengers_accepts_attached_csv_headers(tmp_path):
    source = tmp_path / "passengers.csv"
    source.write_text(
        "Month,#Passengers\n1949-01,112\n1949-02,118\n",
        encoding="utf-8",
    )

    result = load_airpassengers(source)

    assert result.index.freqstr == "MS"
    assert result.name == "air_passengers"
    assert result.tolist() == [112, 118]


def test_loader_rejects_gaps_in_monthly_observations(tmp_path):
    source = tmp_path / "gapped.csv"
    source.write_text(
        '"date","value"\n1991-07-01,3.5\n1991-09-01,3.8\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing values or months"):
        load_retail(source)


def test_loader_rejects_missing_explicit_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset file does not exist"):
        load_retail(tmp_path / "missing.csv")
