"""Offline tests for tools/convert_mrms_echotop.py, on a small synthetic GRIB message.

    pip install eccodes numpy pytest
    pytest -q tests/test_mrms_echotop.py
"""
import datetime as dt
import os
import sys

import eccodes
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))

import convert_mrms_echotop as mrms  # noqa: E402

# 4 x 5 cells, first cell at 28.495N 84.095W, like an MRMS corner.
KM = np.array([[-3, -3, -1, -1, 1.0],
               [-3, -1, 5.5, 6.0, 2.0],
               [-1, 17.25, 0.5, 0.0, 3.0],
               [-1, 8.0, 9.0, 10.0, 4.0]])


def message(values=KM, number=44):
    gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        for key, value in {
            "discipline": 209, "parameterCategory": 3, "parameterNumber": number,
            "year": 2022, "month": 9, "day": 28, "hour": 18, "minute": 2, "second": 37,
            "Ni": 5, "Nj": 4,
            "latitudeOfFirstGridPointInDegrees": 28.495, "latitudeOfLastGridPointInDegrees": 28.465,
            "longitudeOfFirstGridPointInDegrees": 275.905, "longitudeOfLastGridPointInDegrees": 275.945,
            "iDirectionIncrementInDegrees": 0.01, "jDirectionIncrementInDegrees": 0.01,
            "decimalPrecision": 3,
        }.items():
            eccodes.codes_set(gid, key, value)
        eccodes.codes_set_values(gid, values.reshape(-1))
        return eccodes.codes_get_message(gid)
    finally:
        eccodes.codes_release(gid)


def test_time_keeps_seconds():
    t, *_ = mrms.decode(message(), (-85, -84, 28, 29))
    assert t == dt.datetime(2022, 9, 28, 18, 2, 37, tzinfo=dt.timezone.utc).timestamp()


def test_crop_picks_the_right_cells():
    _, lat, lon, km = mrms.decode(message(), (-84.09, -84.06, 28.47, 28.49))
    assert lat.tolist() == [28.485, 28.475]
    assert lon.tolist() == [-84.085, -84.075, -84.065]
    assert np.allclose(km, KM[1:3, 1:4], atol=1e-3)


def test_feet_and_special_values():
    feet, status = mrms.to_feet(KM)
    assert feet[2, 1] == pytest.approx(56594.49, abs=0.01)  # 17.25 km
    assert feet[2, 3] == 0 and status[2, 3] == mrms.ECHO  # zero is a height, not a gap
    assert (status[KM == -1] == mrms.NO_ECHO).all() and (status[KM == -3] == mrms.NO_COVERAGE).all()
    assert np.array_equal(np.isnan(feet), KM < 0)


def test_rejects_bad_input():
    with pytest.raises(ValueError, match="unknown special"):
        mrms.to_feet(np.array([[-99.0]]))
    with pytest.raises(ValueError, match="EchoTop_18"):
        mrms.decode(message(number=45), (-85, -84, 28, 29))
    with pytest.raises(ValueError, match="overlap"):
        mrms.decode(message(), (0, 1, 0, 1))
