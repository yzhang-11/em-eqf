# Reference: https://zenodo.org/records/8161777 - Using Deep Learning for Flexible and Scalable Earthquake Forecasting.
import io
import hashlib
import logging
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
import requests
import torch
from src.data import Catalog, TppDataset, Sequence, default_catalogs_dir
from src.data.preprocessing import resolve_tied_times
from ..utils.catalog_utils import train_val_test_split_sequence
from src.utils.catalog_pathing import (
    build_hashed_catalog_root,
    refresh_cached_metadata,
    resolve_dataset_data_dir,
    to_serializable_ts,
)

logger = logging.getLogger(__name__)

COL_NAMES = [
    "date",
    "time",
    "ET",
    "GT",
    "magnitude",
    "M",
    "latitude",
    "longitude",
    "depth",
    "Q",
    "EVID",
    "NPH",
    "NGRM",
]

def read_scedc_records(source, usecols=None):
    """Read SCEDC event rows, including the first row after each commented header."""
    frame = pd.read_csv(source, sep=r"\s+", header=None, names=COL_NAMES,
                        usecols=usecols, comment="#", index_col=False)
    # Adding the clock as a duration also accepts times whose seconds reach 60.
    frame["date_time"] = pd.to_datetime(frame["date"]) + pd.to_timedelta(frame["time"])
    return frame


def select_scedc_earthquakes(frame):
    """Keep earthquake events of every reported magnitude type."""
    return frame.loc[frame["ET"].eq("eq")]


@Catalog.register(name="SCEDC-Standard")
class SCEDC(Catalog):
    url = "https://service.scedc.caltech.edu/ftp/catalogs/SCEC_DC/"

    def __init__(
        self,
        root_dir: Union[str, Path] = default_catalogs_dir / "SCEDC" / "catalogs",
        catalog_file: Union[str, Path] = None,
        mag_completeness: float = 2.0,
        train_start_ts: pd.Timestamp = pd.Timestamp("1985-01-01"),
        val_start_ts: pd.Timestamp = pd.Timestamp("2005-01-01"),
        test_start_ts: pd.Timestamp = pd.Timestamp("2014-01-01"),
    ):
        self.catalog_file = None if catalog_file is None else Path(catalog_file).resolve()
        self.raw_catalog = resolve_dataset_data_dir(root_dir) / "raw" / "scedc_1981_2019.catalog"
        start_ts = pd.Timestamp("1981-01-01")
        end_ts = pd.Timestamp("2020-01-01")
        if train_start_ts is None:
            train_start_ts = start_ts
        train_start_ts = pd.Timestamp(train_start_ts)
        val_start_ts = pd.Timestamp(val_start_ts)
        test_start_ts = pd.Timestamp(test_start_ts)

        catalog_cfg = {
            "mag_completeness": float(mag_completeness),
            "time_processing": "stable-half-resolution-f64-v1",
            "train_start_ts": to_serializable_ts(train_start_ts),
            "val_start_ts": to_serializable_ts(val_start_ts),
            "test_start_ts": to_serializable_ts(test_start_ts),
        }
        # Explicit CSVs without ET are already-selected inputs supplied by the caller.
        if self.catalog_file is None or "ET" in pd.read_csv(self.catalog_file, nrows=0).columns:
            catalog_cfg["event_type_filter"] = "ET == eq"
        if self.catalog_file is not None:
            catalog_cfg["source_sha256"] = hashlib.sha256(self.catalog_file.read_bytes()).hexdigest()
            catalog_cfg["threshold_operator"] = ">="
        elif self.raw_catalog.is_file():
            catalog_cfg["source_sha256"] = hashlib.sha256(self.raw_catalog.read_bytes()).hexdigest()
            catalog_cfg["threshold_operator"] = ">"
        self.root_dir = build_hashed_catalog_root(root_dir, catalog_cfg, migrate_legacy=False)
        metadata = {
            "name": f"SCEDC",
            "freq": "1D",
            "mag_roundoff_error": 0.1,
            "mag_completeness": mag_completeness,
            "start_ts": start_ts,
            "end_ts": end_ts,
            "train_start_ts": train_start_ts,
            "val_start_ts": val_start_ts,
            "test_start_ts": test_start_ts,
        }
        refresh_cached_metadata(
            root_dir=self.root_dir,
            metadata=metadata,
            required_files=("full_sequence.pt",),
        )
        super().__init__(root_dir=self.root_dir, metadata=metadata)

        # Load the full sequence
        self.full_sequence = TppDataset.load_from_disk(
            self.root_dir / "full_sequence.pt"
        )[0]

        # Split full sequence into train / val / test parts
        self._split_datasets()

    def _split_datasets(self):
        seq_train, seq_val, seq_test = train_val_test_split_sequence(
            seq=self.full_sequence,
            start_ts=self.metadata["start_ts"],
            train_start_ts=self.metadata["train_start_ts"],
            val_start_ts=self.metadata["val_start_ts"],
            test_start_ts=self.metadata["test_start_ts"],
            half_open=True,
        )
        self.train = TppDataset([seq_train])
        self.val = TppDataset([seq_val])
        self.test = TppDataset([seq_test])
    
    @property
    def required_files(self):
        return ["full_sequence.pt", "metadata.pt"]

    def _annual_sources(self):
        if self.raw_catalog.is_file():
            logger.info("Reading SCEDC catalog from %s", self.raw_catalog)
            yield self.raw_catalog
            return

        logger.info("Downloading SCEDC annual catalogs from %s", self.url)
        proxies = None
        for year in range(self.metadata["start_ts"].year, self.metadata["end_ts"].year):
            url = f"{self.url}{year}.catalog"
            try:
                response = requests.get(url=url, proxies=proxies, timeout=(10, 60))
            except requests.exceptions.ProxyError:
                if proxies is not None:
                    raise
                logger.warning("SCEDC proxy unavailable. Retrying the annual catalogs directly.")
                proxies = {"https": None, "http": None, "all": None}
                response = requests.get(url=url, proxies=proxies, timeout=(10, 60))
            yield io.BytesIO(response.content)

    def generate_catalog(self):
        if self.catalog_file is not None:
            raw_df = pd.read_csv(self.catalog_file)
            raw_df["date_time"] = pd.to_datetime(raw_df["ts"], format="mixed")
        else:
            raw_df = pd.concat(
                (read_scedc_records(source) for source in self._annual_sources()),
                ignore_index=True,
            )

        if "ET" in raw_df.columns:
            raw_df = select_scedc_earthquakes(raw_df)
        raw_df = raw_df.sort_values(by=["date_time"], kind="stable")
        keep = (raw_df["magnitude"] >= self.metadata["mag_completeness"] if self.catalog_file is not None
                else raw_df["magnitude"] > self.metadata["mag_completeness"])
        subset_df = raw_df.loc[keep]

        start_ts = self.metadata["start_ts"]
        end_ts = self.metadata["end_ts"]

        assert subset_df.date_time.min() > start_ts
        assert subset_df.date_time.max() < end_ts

        t_start = 0.0
        t_end = (end_ts - start_ts) / pd.Timedelta("1 day")

        arrival_times = (
            (subset_df.date_time - start_ts) / pd.Timedelta("1 day")
        ).values
        arrival_times = resolve_tied_times(arrival_times, 0.01 / 86400, t_end)
        inter_times = np.diff(arrival_times, prepend=[t_start], append=[t_end])
        mag = subset_df["magnitude"].values
        seq = Sequence(
            inter_times=torch.as_tensor(inter_times, dtype=torch.float64),
            mag=torch.as_tensor(mag, dtype=torch.float32),
        )
        subset_df.to_csv(self.root_dir / "catalog.csv")
        dataset = TppDataset(sequences=[seq])
        dataset.save_to_disk(self.root_dir / "full_sequence.pt")
