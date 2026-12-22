"""Run with: GLIDER_SAMPLES="<folder of glider folders>" pytest"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
import glider_data as gd
import plots

CACHE = Path(__file__).parent.parent / "cache"
ROOT = os.environ.get("GLIDER_SAMPLES")
FOLDERS = sorted(p for p in Path(ROOT).iterdir() if p.is_dir()) if ROOT else []


def fake(**series):
    data = gd.GliderData([], CACHE)
    for name, values in series.items():
        data.sensors[name] = ""
        data.series[name] = (1.7e9 + np.arange(len(values)) * 60.0, np.array(values, float))
    return data


def test_camera_states():
    name = gd.CAMERA
    assert fake().camera()[0] == "missing"
    assert fake(**{name: [5, 5, 5]}).camera()[0] == "warning"
    assert fake(**{name: [5, 9, 2]}).camera()[0] == "warning"
    assert fake(**{name: [5, 9, 12]}).camera() == ("good", "The image count increased by 7 (from 5 to 12).")


def test_dive_only_sampling_is_not_a_climb():
    t = np.r_[np.arange(50) * 20.0, 9000 + np.arange(50) * 20.0]
    assert plots.diving(t, np.r_[np.arange(50) * 10.0, np.arange(50) * 10.0]).all()
    assert not plots.diving(t[:50], np.arange(50)[::-1] * 10.0).any()


def test_missing_cache_is_explained(tmp_path):
    if not FOLDERS:
        pytest.skip("no samples")
    data = gd.GliderData(gd.find_dives(FOLDERS[0])[:1], tmp_path)
    assert not data.series and "cache file is not in" in data.problems[0]


@pytest.mark.parametrize("folder", FOLDERS, ids=lambda p: p.name)
def test_real_dives(folder):
    dives = gd.find_dives(folder)
    data = gd.GliderData(dives, CACHE)
    t, salinity = data.series["salinity"]
    assert 30 < salinity.min() and salinity.max() < 36
    # CTD depth should agree with the vehicle's own depth.
    tm, m_depth = data.series["m_depth"]
    near = np.abs(tm[np.searchsorted(tm, t).clip(1, len(tm) - 1)] - t) < 60
    difference = data.science_depth(t)[near] - np.interp(t[near], tm, m_depth)
    assert near.sum() > 100 and np.median(np.abs(difference)) < 5
    assert plots.engineering(data, gd.ENGINEERING + gd.MORE_ENGINEERING) and plots.science(data)
