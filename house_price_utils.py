
import re
import numpy as np
import pandas as pd


def parse_bhk(value):
    """Extract the number of bedrooms from values such as '2 BHK'."""
    if pd.isna(value):
        return np.nan

    match = re.search(r"(\d+(?:\.\d+)?)", str(value))
    return float(match.group(1)) if match else np.nan


def parse_sqft(value):
    """Convert different area units and ranges into square feet."""
    if pd.isna(value):
        return np.nan

    text = str(value).strip().lower().replace(",", "")

    # Conversion factors to square feet
    factors = {
        "sq. meters": 10.7639,
        "sq. meter": 10.7639,
        "sq meters": 10.7639,
        "sq meter": 10.7639,
        "square meters": 10.7639,
        "square meter": 10.7639,
        "sq. yards": 9,
        "sq. yard": 9,
        "sq yards": 9,
        "sq yard": 9,
        "square yards": 9,
        "square yard": 9,
        "acres": 43560,
        "acre": 43560,
        "perch": 272.25,
        "cents": 435.6,
        "cent": 435.6,
        "guntha": 1089,
        "grounds": 2400,
        "ground": 2400,
    }

    for unit, factor in factors.items():
        if unit in text:
            text = text.replace(unit, "")
            numbers = re.findall(r"\d+(?:\.\d+)?", text)

            if not numbers:
                return np.nan

            values = [float(n) for n in numbers]
            return (sum(values) / len(values)) * factor

    # Ordinary square-foot values and ranges
    numbers = re.findall(r"\d+(?:\.\d+)?", text)

    if not numbers:
        return np.nan

    values = [float(n) for n in numbers]
    return sum(values) / len(values)


def clean_data(df):
    """Clean the Bengaluru housing dataset for model training."""
    df = df.copy()

    # Correct accidental column-name prefix.
    if "broarea_type" in df.columns:
        df = df.rename(columns={"broarea_type": "area_type"})

    required = {"location", "size", "total_sqft", "bath", "price"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing)}"
        )

    # Remove duplicate rows.
    df = df.drop_duplicates()

    # Convert target and numerical fields.
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["bath"] = pd.to_numeric(df["bath"], errors="coerce")
    df["total_sqft"] = df["total_sqft"].apply(parse_sqft)
    df["bhk"] = df["size"].apply(parse_bhk)

    # Clean location names.
    df["location"] = df["location"].astype("string").str.strip()
    df["location"] = df["location"].replace("", pd.NA)

    # Keep rows with valid model inputs and target.
    df = df.dropna(
        subset=["location", "total_sqft", "bath", "bhk", "price"]
    )

    # Remove impossible or invalid values.
    df = df[
        (df["total_sqft"] > 0)
        & (df["bath"] > 0)
        & (df["bhk"] > 0)
        & (df["price"] > 0)
    ]

    # Remove records with implausible area per bedroom.
    df = df[df["total_sqft"] / df["bhk"] >= 200]

    # Remove extremely large property areas.
    df = df[df["total_sqft"] <= 10000]

    # Group rare locations.
    location_counts = df["location"].value_counts()
    common_locations = set(location_counts[location_counts >= 15].index)

    df["location"] = df["location"].apply(
        lambda location: (
            location if location in common_locations else "Other"
        )
    )

    # Use area type when available.
    if "area_type" not in df.columns:
        df["area_type"] = "Unknown"

    df["area_type"] = (
        df["area_type"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
    )

    return df
