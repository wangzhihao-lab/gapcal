"""Tests of code/e22_deep_conf.py (the IGNNK set-up of the confirmation data around e17_deep.py run).

Run (from the project root):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    .venv/bin/python -I -m pytest code/tests/test_e22_deep_conf.py -q
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import e5_ignnk as ei
import e13_deep as e13
import e17_deep as e17d
import e22_deep_conf as e22
from uk_core import haversine_matrix

ROOT = Path(__file__).resolve().parents[2]


def _fake_data(tmp_path: Path, name: str) -> Path:
    """A data directory with a tiny clean/<name>.npz (coordinates only matter)."""
    (tmp_path / "clean").mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    lat = rng.uniform(30.0, 45.0, 12)
    lon = rng.uniform(-120.0, -75.0, 12)
    np.savez(tmp_path / "clean" / f"{name}.npz", lat=lat, lon=lon)
    return tmp_path


def _ignnk_haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """external/IGNNK/utils.py:28-41 as written (metres)."""
    lon1, lat1, lon2, lat2 = map(math.radians, [lon1, lat1, lon2, lat2])
    a = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * math.asin(math.sqrt(a)) * 6371 * 1000


def test_patch_adds_and_restores() -> None:
    before = (e13.DATASETS, ei.official_config, ei.dataset_adjacency)
    with e22.apply_patch():
        for name in e22.DATASETS:
            assert name in e13.DATASETS
            assert ei.official_config(name) == ei.IGNNKConfig()
        assert ei.official_config("metr_la") == before[1]("metr_la")
        args = e17d._parse_args(["run", "--splits-dir", "s", "--data-dir", "d", "--out-dir", "o", "--log-file", "l",
                                 "--datasets", *e22.DATASETS, "--deploy-start", "0", "--deploy-end", "1"])
        assert args.datasets == list(e22.DATASETS)
    assert (e13.DATASETS, ei.official_config, ei.dataset_adjacency) == before
    for name in e22.DATASETS:
        with pytest.raises(ValueError):
            ei.official_config(name)


def test_patch_restores_after_error() -> None:
    before = (e13.DATASETS, ei.official_config, ei.dataset_adjacency)
    with pytest.raises(RuntimeError), e22.apply_patch():
        raise RuntimeError("boom")
    assert (e13.DATASETS, ei.official_config, ei.dataset_adjacency) == before


@pytest.mark.parametrize("name", e22.DATASETS)
def test_adjacency_rule(tmp_path: Path, name: str) -> None:
    data = _fake_data(tmp_path, name)
    with e22.apply_patch():
        adj, info = ei.dataset_adjacency(data, name)
    with np.load(data / "clean" / f"{name}.npz") as z:
        lat, lon = z["lat"], z["lon"]
    d = haversine_matrix(lat, lon)
    np.testing.assert_array_equal(adj, np.exp(-d / 100.0))
    assert np.all(np.diag(adj) == 1.0) and np.all(adj > 0)
    # the IGNNK original on the same coordinates (metres, np.exp(-sim/10000/10)); radii 6371 vs 6371.0088 km
    sim = np.array([[_ignnk_haversine_m(lon[i], lat[i], lon[j], lat[j]) for j in range(lat.size)]
                    for i in range(lat.size)])
    np.testing.assert_allclose(adj, np.exp(-sim / 10000 / 10), rtol=1e-4, atol=0)
    off = ~np.eye(lat.size, dtype=bool)
    assert info["length"] == 100.0 and info["length_unit"] == "km" and info["threshold"] is None
    assert info["edge_share_off_diagonal"] == 1.0
    assert info["share_off_diagonal_above_describe_weight"] == pytest.approx(float((adj[off] > 0.1).mean()))
    assert len(str(info["driver_sha256"])) == 64 and "utils.py:175" in str(info["source"])


def test_source_line_is_the_cited_rule() -> None:
    src = ROOT / "external" / "IGNNK" / "utils.py"
    if not src.is_file():  # only basic_structure.py goes to the cloud machine (PUSH_IGNNK=1)
        pytest.skip(f"{src} not present")
    lines = src.read_text().splitlines()
    assert lines[174].strip() == "sim = np.exp(-sim/10000/10)"
    assert "return c * r * 1000" in "\n".join(lines[27:41]) and "r = 6371" in "\n".join(lines[27:41])


def test_other_datasets_unchanged(tmp_path: Path) -> None:
    data = _fake_data(tmp_path, "nrel_al")
    with e22.apply_patch(), pytest.raises(ValueError, match="no IGNNK graph rule"):
        ei.dataset_adjacency(data, "nrel_al")


def test_bad_length(tmp_path: Path) -> None:
    data = _fake_data(tmp_path, "aqs_pm25")
    with pytest.raises(ValueError):
        e22.ushcn_adjacency(data, "aqs_pm25", 0.0)


def test_check_graph(tmp_path: Path) -> None:
    data = _fake_data(tmp_path, "aurn_pm25")
    _, info = e22.ushcn_adjacency(data, "aurn_pm25")
    out = tmp_path / "out"
    out.mkdir()
    cfg = {"e17deep": {"ignnk": {"aurn_pm25": {"graph": info}}}}
    (out / "config.json").write_text(json.dumps(cfg))
    assert e22.graph_problems(out, "aurn_pm25") == []
    assert e22.main(["check-graph", "--out-dir", str(out), "--dataset", "aurn_pm25"]) == 0
    assert e22.graph_problems(out, "aqs_pm25")  # no record for the other dataset
    old = dict(info, length=1092.7, rule="sigma rule", threshold=0.1)
    (out / "config.resume_x.json").write_text(json.dumps({"e17deep": {"ignnk": {"aurn_pm25": {"graph": old}}}}))
    bad = e22.graph_problems(out, "aurn_pm25")
    assert len(bad) == 3 and all(b.startswith("config.resume_x.json") for b in bad)
    assert e22.main(["check-graph", "--out-dir", str(out), "--dataset", "aurn_pm25"]) == 1
    assert e22.graph_problems(tmp_path / "missing", "aurn_pm25")
