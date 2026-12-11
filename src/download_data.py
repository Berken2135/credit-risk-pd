"""Download the UCI 'Default of Credit Card Clients' dataset and save a clean
CSV to data/default_credit_card_clients.csv.

Run it directly:  python -m src.download_data
Or import and call ensure_data() from the notebook.
"""

from __future__ import annotations

import io
import os
import ssl
import zipfile
import urllib.request

import pandas as pd


def _ssl_context() -> ssl.SSLContext:
    """Build an SSL context with proper root certificates.

    On some macOS Python installs the default certificate store is empty, so
    we point at certifi's bundle when it is available."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()

UCI_URL = ("https://archive.ics.uci.edu/static/public/350/"
           "default+of+credit+card+clients.zip")
DEFAULT_PATH = "data/default_credit_card_clients.csv"


def _build_clean_frame(xls_bytes: bytes) -> pd.DataFrame:
    """Read the UCI .xls (which has a two-row header) into a tidy frame."""
    df = pd.read_excel(io.BytesIO(xls_bytes), header=1)
    df = df.rename(columns={"default payment next month": "default"})
    df = df.drop(columns=["ID"])
    return df


def download() -> pd.DataFrame:
    """Download and return the clean frame. Tries ucimlrepo first, then the
    UCI zip URL as a fallback."""
    try:
        from ucimlrepo import fetch_ucirepo
        ds = fetch_ucirepo(id=350)
        df = pd.concat([ds.data.features, ds.data.targets], axis=1)
        df = df.rename(columns={"default payment next month": "default",
                                "Y": "default"})
        if "default" in df.columns:
            return df
    except Exception:
        pass  # fall back to the direct download

    with urllib.request.urlopen(UCI_URL, context=_ssl_context()) as resp:
        zip_bytes = resp.read()
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        name = [n for n in zf.namelist() if n.endswith(".xls")][0]
        xls_bytes = zf.read(name)
    return _build_clean_frame(xls_bytes)


def ensure_data(path: str = DEFAULT_PATH) -> str:
    """Make sure the clean CSV exists; download it if it does not. Returns the
    path so the notebook can read it straight away."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df = download()
        df.to_csv(path, index=False)
        print(f"Downloaded and saved {len(df):,} rows to {path}")
    else:
        print(f"Using cached data at {path}")
    return path


if __name__ == "__main__":
    ensure_data()
