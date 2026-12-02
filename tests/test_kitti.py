"""Tests for the KITTI OXTS loader: file parsing and frame conversions."""

from __future__ import annotations

import numpy as np
import pytest

from carcajou.datasets import kitti

STAMPS = [
    "2011-09-30 12:00:00.000000000",
    "2011-09-30 12:00:00.100000000",
    "2011-09-30 12:00:00.200000000",
]


def _packet(**over: float) -> str:
    vals = dict.fromkeys(kitti.OXTS_FIELDS, 0.0)
    vals.update(lat=49.0, lon=8.4, alt=100.0, **over)
    return " ".join(str(vals[k]) for k in kitti.OXTS_FIELDS)


def _write_sequence(root, packets: list[str]) -> None:
    oxts = root / "oxts"
    (oxts / "data").mkdir(parents=True)
    (oxts / "timestamps.txt").write_text("\n".join(STAMPS[: len(packets)]) + "\n")
    for i, text in enumerate(packets):
        (oxts / "data" / f"{i:010d}.txt").write_text(text + "\n")


def test_timestamps_are_relative_with_subsecond_precision(tmp_path):
    _write_sequence(tmp_path, [_packet()] * 3)
    seq = kitti.load(tmp_path)
    np.testing.assert_allclose(seq.traj.t, [0.0, 0.1, 0.2], atol=1e-6)
    assert len(seq.imus) == 2
    assert len(seq.fixes) == 3


def test_east_heading_becomes_ned_yaw_90_degrees(tmp_path):
    # KITTI yaw 0 = east. In NED the body x axis must then point east (+y).
    _write_sequence(tmp_path, [_packet(yaw=0.0)] * 3)
    R = kitti.load(tmp_path).traj.R
    np.testing.assert_allclose(R[0] @ [1, 0, 0], [0, 1, 0], atol=1e-9)


def test_north_heading_becomes_ned_yaw_zero(tmp_path):
    _write_sequence(tmp_path, [_packet(yaw=np.pi / 2)] * 3)
    R = kitti.load(tmp_path).traj.R
    np.testing.assert_allclose(R[0] @ [1, 0, 0], [1, 0, 0], atol=1e-9)


def test_velocity_enu_to_ned(tmp_path):
    _write_sequence(tmp_path, [_packet(vn=3.0, ve=4.0, vu=1.0)] * 3)
    v = kitti.load(tmp_path).traj.v
    np.testing.assert_allclose(v[0], [3.0, 4.0, -1.0])


def test_body_axes_flip_to_frd(tmp_path):
    _write_sequence(tmp_path, [_packet(af=1.0, al=2.0, au=3.0, wf=0.1, wl=0.2, wu=0.3)] * 3)
    imu = kitti.load(tmp_path).imus[0]
    np.testing.assert_allclose(imu.f, [1.0, -2.0, -3.0])
    np.testing.assert_allclose(imu.w, [0.1, -0.2, -0.3])


def test_gravity_detection_true_positives_and_negatives():
    at_rest_specific = np.tile([0.0, 0.0, -9.81], (10, 1))
    at_rest_free = np.zeros((10, 3))
    odd = np.tile([0.0, 0.0, 5.0], (10, 1))
    assert kitti.detect_gravity_convention(at_rest_specific, slice(0, 10)) == "specific-force"
    assert kitti.detect_gravity_convention(at_rest_free, slice(0, 10)) == "gravity-removed"
    assert kitti.detect_gravity_convention(odd, slice(0, 10)) == "unknown"


def test_add_gravity_back_restores_specific_force(tmp_path):
    # Level, stationary, gravity already removed: au = 0.
    _write_sequence(tmp_path, [_packet()] * 3)
    without = kitti.load(tmp_path)
    assert kitti.detect_gravity_convention(
        np.array([s.f for s in without.imus]), slice(0, 2)
    ) == "gravity-removed"

    fixed = kitti.load(tmp_path, add_gravity_back=True)
    f = np.array([s.f for s in fixed.imus])
    assert kitti.detect_gravity_convention(f, slice(0, 2)) == "specific-force"
    assert f[0, 2] == pytest.approx(-9.81, abs=0.05)


def test_missing_packets_raise(tmp_path):
    (tmp_path / "oxts" / "data").mkdir(parents=True)
    (tmp_path / "oxts" / "timestamps.txt").write_text(STAMPS[0] + "\n")
    with pytest.raises(FileNotFoundError):
        kitti.load(tmp_path)


def test_validate_against_truth_reports_rate(tmp_path):
    _write_sequence(tmp_path, [_packet()] * 3)
    report = kitti.validate_against_truth(kitti.load(tmp_path), still=slice(0, 2))
    assert report["rate_hz"] == pytest.approx(10.0, rel=1e-3)
    assert report["n_epochs"] == 3
