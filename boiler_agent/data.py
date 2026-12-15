"""Loading of the data pack (units, tags, process graph, telemetry)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import pandas as pd

DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
META_COLS = ("case_id", "offset_s", "row")


@dataclass(frozen=True)
class DataPack:
    units: pd.DataFrame
    tags: pd.DataFrame
    edges: pd.DataFrame
    signals: pd.DataFrame
    cases: pd.DataFrame

    @property
    def tag_names(self) -> list[str]:
        return [c for c in self.signals.columns if c not in META_COLS]

    def case_frame(self, case_id: str) -> pd.DataFrame:
        df = self.signals[self.signals["case_id"] == case_id]
        if df.empty:
            raise KeyError(f"unknown case_id {case_id!r}; known: {sorted(self.signals['case_id'].unique())}")
        return df.sort_values("offset_s").set_index("offset_s")

    def tag_meta(self, tag: str) -> dict:
        row = self.tags[self.tags["tag"] == tag]
        if row.empty:
            raise KeyError(f"unknown tag {tag!r}")
        return row.iloc[0].to_dict()

    def unit_meta(self, unit: str) -> dict:
        row = self.units[self.units["unit"] == unit]
        if row.empty:
            raise KeyError(f"unknown unit {unit!r}")
        return row.iloc[0].to_dict()


@lru_cache(maxsize=4)
def load(data_dir: str = DEFAULT_DATA_DIR) -> DataPack:
    def rd(name: str) -> pd.DataFrame:
        return pd.read_csv(os.path.join(data_dir, name), keep_default_na=False, na_values=[""])

    units = rd("units.csv").fillna("")
    tags = rd("tags.csv").fillna("")
    edges = rd("process_edges.csv")
    edges["back_edge"] = edges["back_edge"].astype(str).str.lower() == "true"
    signals = pd.read_csv(os.path.join(data_dir, "signals.csv"))
    cases = rd("cases.csv")
    return DataPack(units=units, tags=tags, edges=edges, signals=signals, cases=cases)
