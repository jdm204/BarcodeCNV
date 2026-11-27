"""Lossless JSON descriptors and non-pickle NumPy arrays for stage snapshots.

This deliberately supports scientific tables/metadata, not arbitrary Python
objects. Unsupported values fail explicitly rather than being stringified.
"""

import math

import numpy as np
import pandas as pd


class Encoder:
    def __init__(self):
        self.arrays = {}

    def encode(self, value):
        if value is pd.NA:
            return {"type": "missing"}
        if isinstance(value, np.generic):
            value = value.item()
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, float):
            return (
                value
                if math.isfinite(value)
                else {"type": "float", "value": str(value)}
            )
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                return {
                    "type": "object_array",
                    "shape": list(value.shape),
                    "values": [self.encode(x) for x in value.flat],
                }
            if value.dtype.fields is not None:
                raise TypeError(
                    "structured arrays are not supported in stage snapshots"
                )
            key = f"array_{len(self.arrays)}"
            self.arrays[key] = value
            return {
                "type": "array",
                "key": key,
                "shape": list(value.shape),
                "dtype": value.dtype.str,
            }
        if isinstance(value, (tuple, list)):
            return {
                "type": "tuple" if isinstance(value, tuple) else "list",
                "values": [self.encode(x) for x in value],
            }
        if isinstance(value, dict):
            return {
                "type": "dict",
                "items": [[self.encode(k), self.encode(v)] for k, v in value.items()],
            }
        if isinstance(value, pd.DataFrame):
            return {
                "type": "frame",
                "index": self.encode(value.index),
                "columns": self.encode(value.columns),
                "attrs": self.encode(value.attrs),
                "data": [
                    self.series(value.iloc[:, i]) for i in range(len(value.columns))
                ],
            }
        if isinstance(value, pd.RangeIndex):
            return {
                "type": "range_index",
                "start": value.start,
                "stop": value.stop,
                "step": value.step,
                "name": self.encode(value.name),
            }
        if isinstance(value, pd.MultiIndex):
            raise TypeError("MultiIndex is not supported in stage snapshots")
        if isinstance(value, pd.Index):
            return {
                "type": "index",
                "data": self.series(pd.Series(value)),
                "name": self.encode(value.name),
            }
        raise TypeError(f"unsupported stage snapshot value: {type(value).__name__}")

    def series(self, series):
        dtype = series.dtype
        data = {"values": self.encode(series.to_numpy()), "dtype": str(dtype)}
        if isinstance(dtype, pd.CategoricalDtype):
            data.update(categories=self.encode(dtype.categories), ordered=dtype.ordered)
        elif isinstance(dtype, pd.StringDtype):
            data["storage"] = dtype.storage
        return data


class Decoder:
    def __init__(self, arrays):
        self.arrays = arrays

    def decode(self, value):
        if value is None or isinstance(value, (str, bool, int, float)):
            return value
        tag = value["type"]
        if tag == "missing":
            return pd.NA
        if tag == "float":
            if value["value"] not in ("nan", "inf", "-inf"):
                raise ValueError("invalid nonfinite scalar")
            return float(value["value"])
        if tag == "array":
            array = self.arrays[value["key"]]
            if list(array.shape) != value["shape"] or array.dtype.str != value["dtype"]:
                raise ValueError(
                    "snapshot array shape/dtype disagrees with its descriptor"
                )
            return array.copy()
        if tag == "object_array":
            array = np.empty(len(value["values"]), dtype=object)
            array[:] = [self.decode(x) for x in value["values"]]
            return array.reshape(value["shape"])
        if tag in ("tuple", "list"):
            values = [self.decode(x) for x in value["values"]]
            return tuple(values) if tag == "tuple" else values
        if tag == "dict":
            return {self.decode(k): self.decode(v) for k, v in value["items"]}
        if tag == "range_index":
            return pd.RangeIndex(
                value["start"],
                value["stop"],
                value["step"],
                name=self.decode(value["name"]),
            )
        if tag == "index":
            return pd.Index(
                self.series(value["data"]).array, name=self.decode(value["name"])
            )
        if tag == "frame":
            index, columns = self.decode(value["index"]), self.decode(value["columns"])
            if len(columns) != len(value["data"]):
                raise ValueError("snapshot table columns disagree")
            series = [self.series(x) for x in value["data"]]
            if any(len(x) != len(index) for x in series):
                raise ValueError("snapshot table rows disagree")
            frame = pd.concat(series, axis=1) if series else pd.DataFrame(index=index)
            frame.index, frame.columns = index, columns
            frame.attrs = self.decode(value["attrs"])
            return frame
        raise ValueError(f"unsupported stage snapshot encoding: {tag!r}")

    def series(self, data):
        dtype = data["dtype"]
        if dtype == "category":
            dtype = pd.CategoricalDtype(
                self.decode(data["categories"]), ordered=data["ordered"]
            )
        elif "storage" in data:
            dtype = (
                pd.StringDtype(storage=data["storage"], na_value=np.nan)
                if dtype == "str"
                else pd.StringDtype(storage=data["storage"])
            )
        return pd.Series(self.decode(data["values"]), dtype=dtype)
