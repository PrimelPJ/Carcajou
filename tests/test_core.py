"""Core correctness tests.

``test_mechanization_reproduces_truth`` is the load-bearing one. If the
noise-free INS does not retrace the reference trajectory to sub-millimetre
accuracy, every benchmark number downstream is meaningless.
"""

from __future__ import annotations

import numpy as np
import pytest

from carcajou.datasets.synthetic import (
    Segment,
    corrupt_imu,
    make_trajectory,
    perfect_imu,
    simulate_gnss,
)
from carcajou.eskf import Eskf, EskfConfig
from carcajou.frames import (
    LocalTangentPlane,
    angle_between_dcm,
    dcm_to_euler,
    dcm_to_quaternion,
    euler_to_dcm,
    exp_so3,
    log_so3,
    quaternion_to_dcm,
    skew,
)
from carcajou.mechanization import Mechanizer
from carcajou.sensors import CONSUMER_MEMS, INDUSTRIAL_MEMS, SPP


# --------------------------------------------------------------------- frames
def test_skew_matches_cross_product():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=3), rng.normal(size=3)
    assert np.allclose(skew(a) @ b, np.cross(a, b))


def test_exp_log_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(50):
        phi = rng.normal(size=3)
        phi *= rng.uniform(0.0, 3.0) / np.linalg.norm(phi)
        assert np.allclose(log_so3(exp_so3(phi)), phi, atol=1e-10)


def test_exp_so3_is_orthonormal_near_zero():
    R = exp_so3(np.array([1e-14, -2e-14, 3e-14]))
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)


def test_euler_roundtrip():
    rng = np.random.default_rng(2)
    for _ in range(50):
        roll = rng.uniform(-np.pi / 2 + 0.1, np.pi / 2 - 0.1)
        pitch = rng.uniform(-np.pi / 2 + 0.2, np.pi / 2 - 0.2)
        yaw = rng.uniform(-np.pi, np.pi)
        r2, p2, y2 = dcm_to_euler(euler_to_dcm(roll, pitch, yaw))
        assert np.allclose([r2, p2, y2], [roll, pitch, yaw], atol=1e-9)


def test_quaternion_dcm_roundtrip():
    """quaternion_to_dcm(dcm_to_quaternion(R)) should recover R."""
    rng = np.random.default_rng(3)
    for _ in range(50):
        phi = rng.normal(size=3)
        phi *= rng.uniform(0.1, 3.0) / np.linalg.norm(phi)
        R = exp_so3(phi)
        q = dcm_to_quaternion(R)
        R_back = quaternion_to_dcm(q)
        assert np.allclose(R, R_back, atol=1e-12), "DCM->quat->DCM roundtrip failed"


def test_quaternion_to_dcm_identity():
    """Identity quaternion [1,0,0,0] should give identity DCM."""
    R = quaternion_to_dcm(np.array([1.0, 0.0, 0.0, 0.0]))
    assert np.allclose(R, np.eye(3), atol=1e-15)


def test_angle_between_dcm_identity():
    """Angle between a DCM and itself should be zero."""
    R = euler_to_dcm(0.3, -0.1, 1.2)
    assert abs(angle_between_dcm(R, R)) < 1e-10


def test_angle_between_dcm_known():
    """90-degree yaw rotation should give 90 degrees."""
    import math
    R1 = np.eye(3)
    R2 = euler_to_dcm(0.0, 0.0, np.pi / 2)
    assert math.isclose(angle_between_dcm(R1, R2), 90.0, abs_tol=1e-8)


def test_tangent_plane_roundtrip():
    ltp = LocalTangentPlane(np.deg2rad(51.0447), np.deg2rad(-114.0719), 1045.0)
    ned = np.array([1234.0, -567.0, 89.0])
    lat, lon, h = ltp.ned_to_llh(ned)
    assert np.allclose(ltp.llh_to_ned(lat, lon, h), ned, atol=1e-6)


# -------------------------------------------------------------- mechanization
@pytest.fixture(scope="module")
def short_traj():
    return make_trajectory(laps=1, rate_hz=100.0)


def test_mechanization_reproduces_truth(short_traj):
    """Noise-free INS must retrace the generated trajectory exactly."""
    traj = short_traj
    imus = perfect_imu(traj)
    mech = Mechanizer(traj.lat0, traj.h0)

    state = traj.initial_state()
    for imu in imus:
        state = mech.propagate(state, imu, traj.dt)

    pos_err = np.linalg.norm(state.p - traj.p[-1])
    vel_err = np.linalg.norm(state.v - traj.v[-1])
    att_err = np.rad2deg(np.linalg.norm(log_so3(state.R @ traj.R[-1].T)))

    assert pos_err < 1e-3, f"position closure {pos_err:.3e} m"
    assert vel_err < 1e-5, f"velocity closure {vel_err:.3e} m/s"
    assert att_err < 1e-6, f"attitude closure {att_err:.3e} deg"


def test_pure_ins_drifts_without_aiding(short_traj):
    """Sanity check in the other direction: a real IMU must drift."""
    traj = short_traj
    rng = np.random.default_rng(7)
    imus, _, _ = corrupt_imu(perfect_imu(traj), INDUSTRIAL_MEMS, rng, traj.dt)
    mech = Mechanizer(traj.lat0, traj.h0)

    state = traj.initial_state()
    for imu in imus:
        state = mech.propagate(state, imu, traj.dt)

    assert np.linalg.norm(state.p - traj.p[-1]) > 1.0


# ---------------------------------------------------------------------- eskf
def test_filter_estimates_imu_biases(short_traj):
    """With GNSS available the filter must observe the accelerometer and
    gyro biases, not just track position."""
    traj = short_traj
    rng = np.random.default_rng(11)
    clean = perfect_imu(traj)
    imus, b_a, b_g = corrupt_imu(clean, INDUSTRIAL_MEMS, rng, traj.dt)
    fixes = simulate_gnss(traj, SPP, rng)

    cfg = EskfConfig(imu=INDUSTRIAL_MEMS, gnss=SPP)
    ekf = Eskf(Mechanizer(traj.lat0, traj.h0), cfg, traj.initial_state())

    fi = 0
    for imu in imus:
        ekf.predict(imu, traj.dt)
        while fi < len(fixes) and fixes[fi].t <= imu.t + 1e-9:
            ekf.update_gnss_position(fixes[fi].p)
            ekf.update_gnss_velocity(fixes[fi].v)
            fi += 1
        if ekf.is_stationary():
            ekf.update_zupt()

    assert np.linalg.norm(ekf.state.p - traj.p[-1]) < 3.0
    # Bias estimate must beat the turn-on prior it started from.
    assert np.linalg.norm(ekf.state.b_g - b_g[-1]) < np.linalg.norm(b_g[-1])
    assert np.linalg.norm(ekf.state.b_a - b_a[-1]) < np.linalg.norm(b_a[-1])


def test_covariance_stays_positive_definite(short_traj):
    traj = short_traj
    rng = np.random.default_rng(13)
    imus, _, _ = corrupt_imu(perfect_imu(traj), INDUSTRIAL_MEMS, rng, traj.dt)
    fixes = simulate_gnss(traj, SPP, rng)
    cfg = EskfConfig(imu=INDUSTRIAL_MEMS, gnss=SPP)
    ekf = Eskf(Mechanizer(traj.lat0, traj.h0), cfg, traj.initial_state())

    fi = 0
    for imu in imus[:3000]:
        ekf.predict(imu, traj.dt)
        while fi < len(fixes) and fixes[fi].t <= imu.t + 1e-9:
            ekf.update_gnss_position(fixes[fi].p)
            fi += 1
        assert np.all(np.linalg.eigvalsh(ekf.P) > -1e-12)


def test_gate_rejects_gross_outlier(short_traj):
    traj = short_traj
    cfg = EskfConfig(imu=INDUSTRIAL_MEMS, gnss=SPP)
    ekf = Eskf(Mechanizer(traj.lat0, traj.h0), cfg, traj.initial_state())
    assert ekf.update_gnss_position(traj.p[0] + np.array([500.0, 0.0, 0.0])) is False
    assert ekf.stats["gnss_rejected"] == 1


def test_zupt_detector_fires_when_stopped():
    traj = make_trajectory(laps=1, lap=[Segment(20.0, 0.0)], rate_hz=100.0)
    rng = np.random.default_rng(17)
    imus, _, _ = corrupt_imu(perfect_imu(traj), INDUSTRIAL_MEMS, rng, traj.dt)
    cfg = EskfConfig(imu=INDUSTRIAL_MEMS, gnss=SPP)
    ekf = Eskf(Mechanizer(traj.lat0, traj.h0), cfg, traj.initial_state())
    for imu in imus:
        ekf.predict(imu, traj.dt)
        if ekf.is_stationary():
            ekf.update_zupt()
    assert ekf.stats["zupt"] > 100


def test_extended_state_restores_covariance_consistency():
    """Phase 3: with scale factor injected and GM GNSS error on, the 15-state
    filter's 3-sigma claim collapses and the 24-state filter's holds."""
    import numpy as np

    from carcajou.datasets.synthetic import (
        corrupt_imu,
        make_trajectory,
        perfect_imu,
        simulate_gnss,
    )
    from carcajou.eskf import EskfConfig
    from carcajou.pipeline import run_aided_pass
    from carcajou.sensors import GNSS_GRADES, IMU_GRADES

    traj = make_trajectory(laps=1, rate_hz=100.0)
    clean = perfect_imu(traj)
    imu_g, gnss_g = IMU_GRADES["industrial-mems"], GNSS_GRADES["spp-gm"]
    inside = {}
    for ext in (False, True):
        rng = np.random.default_rng(100)
        imus, _, _ = corrupt_imu(clean, imu_g, rng, traj.dt, inject_scale=True)
        fixes = simulate_gnss(traj, gnss_g, rng)
        cfg = EskfConfig(imu=imu_g, gnss=gnss_g, use_zupt=True, use_nhc=True, extended_state=ext)
        pr = run_aided_pass(traj, imus, fixes, cfg)
        err = np.linalg.norm((pr.p - traj.p)[:, :2], axis=1)
        bound = 3.0 * np.linalg.norm(pr.sigma_p[:, :2], axis=1)
        inside[ext] = float(np.mean((err <= bound)[3000:]))
    assert inside[False] < 0.5, "15-state unexpectedly consistent; injection broken?"
    assert inside[True] > 0.9


# ---------------------------------------------------------- wheel speed aiding
def test_wss_reduces_velocity_error(short_traj):
    """Wheel speed aiding should bound forward velocity error during outage."""
    traj = short_traj
    rng = np.random.default_rng(20)
    clean = perfect_imu(traj)
    imus, _, _ = corrupt_imu(clean, INDUSTRIAL_MEMS, rng, traj.dt)
    cfg = EskfConfig(imu=INDUSTRIAL_MEMS, gnss=SPP, use_wss=True, wss_sigma=0.3)
    ekf = Eskf(Mechanizer(traj.lat0, traj.h0), cfg, traj.initial_state())

    # Run without GNSS (outage), only wheel speed
    for k, imu in enumerate(imus[:2000]):
        ekf.predict(imu, traj.dt)
        # Feed true forward speed as wheel speed measurement
        v_fwd = float(traj.R[k + 1].T[0] @ traj.v[k + 1])
        v_fwd += rng.normal(0, 0.3)  # add noise matching sigma
        ekf.update_wss(v_fwd)

    assert ekf.stats["wss_applied"] > 1000
    # Forward velocity should be bounded
    v_b = ekf.state.R.T @ ekf.state.v
    v_b_true = traj.R[2000].T @ traj.v[2000]
    assert abs(v_b[0] - v_b_true[0]) < 2.0, "WSS should bound forward velocity"


# ------------------------------------------------------------- lever arm
def test_lever_arm_improves_gnss_position(short_traj):
    """With a lever arm configured, the GNSS update should correctly account
    for the IMU-to-antenna offset."""
    traj = short_traj
    rng = np.random.default_rng(30)
    clean = perfect_imu(traj)
    imus, _, _ = corrupt_imu(clean, INDUSTRIAL_MEMS, rng, traj.dt)

    lever_arm = np.array([1.5, 0.0, -0.5])  # antenna 1.5m forward, 0.5m up
    # Simulate GNSS fixes at the antenna location, not the IMU
    fixes = simulate_gnss(traj, SPP, rng)
    for fix in fixes:
        idx = int(round(fix.t / traj.dt))
        idx = min(idx, len(traj.R) - 1)
        fix.p = fix.p + traj.R[idx] @ lever_arm

    # Filter WITH lever arm compensation
    cfg_la = EskfConfig(imu=INDUSTRIAL_MEMS, gnss=SPP, lever_arm=lever_arm)
    ekf_la = Eskf(Mechanizer(traj.lat0, traj.h0), cfg_la, traj.initial_state())
    fi = 0
    for imu in imus:
        ekf_la.predict(imu, traj.dt)
        while fi < len(fixes) and fixes[fi].t <= imu.t + 1e-9:
            ekf_la.update_gnss_position(fixes[fi].p)
            fi += 1
    err_la = np.linalg.norm(ekf_la.state.p - traj.p[-1])

    # Filter WITHOUT lever arm compensation (should be worse)
    cfg_no = EskfConfig(imu=INDUSTRIAL_MEMS, gnss=SPP)
    ekf_no = Eskf(Mechanizer(traj.lat0, traj.h0), cfg_no, traj.initial_state())
    fi = 0
    for imu in imus:
        ekf_no.predict(imu, traj.dt)
        while fi < len(fixes) and fixes[fi].t <= imu.t + 1e-9:
            ekf_no.update_gnss_position(fixes[fi].p)
            fi += 1
    err_no = np.linalg.norm(ekf_no.state.p - traj.p[-1])

    assert err_la < err_no, (
        f"lever arm compensation should reduce error: {err_la:.3f} vs {err_no:.3f}"
    )


# --------------------------------------------------------- protection levels
def test_protection_levels_bound_error(short_traj):
    """Protection levels should bound the actual position error."""
    traj = short_traj
    rng = np.random.default_rng(40)
    clean = perfect_imu(traj)
    imus, _, _ = corrupt_imu(clean, INDUSTRIAL_MEMS, rng, traj.dt)
    fixes = simulate_gnss(traj, SPP, rng)
    cfg = EskfConfig(imu=INDUSTRIAL_MEMS, gnss=SPP)
    ekf = Eskf(Mechanizer(traj.lat0, traj.h0), cfg, traj.initial_state())

    fi = 0
    for imu in imus:
        ekf.predict(imu, traj.dt)
        while fi < len(fixes) and fixes[fi].t <= imu.t + 1e-9:
            ekf.update_gnss_position(fixes[fi].p)
            if cfg.use_gnss_velocity:
                ekf.update_gnss_velocity(fixes[fi].v)
            fi += 1

    hpl, vpl = ekf.protection_levels(integrity_risk=1e-3)
    err_h = float(np.linalg.norm(ekf.state.p[:2] - traj.p[-1][:2]))
    err_v = float(abs(ekf.state.p[2] - traj.p[-1][2]))

    # PLs must be positive and should bound the error at this integrity risk
    assert hpl > 0.0
    assert vpl > 0.0
    assert err_h < hpl, f"horizontal error {err_h:.2f} exceeds HPL {hpl:.2f}"
    assert err_v < vpl, f"vertical error {err_v:.2f} exceeds VPL {vpl:.2f}"


def test_protection_levels_grow_during_outage(short_traj):
    """Protection levels should increase when GNSS is unavailable."""
    traj = short_traj
    rng = np.random.default_rng(41)
    clean = perfect_imu(traj)
    imus, _, _ = corrupt_imu(clean, INDUSTRIAL_MEMS, rng, traj.dt)
    fixes = simulate_gnss(traj, SPP, rng)
    cfg = EskfConfig(imu=INDUSTRIAL_MEMS, gnss=SPP)
    ekf = Eskf(Mechanizer(traj.lat0, traj.h0), cfg, traj.initial_state())

    # Converge with GNSS for 2000 epochs
    fi = 0
    for imu in imus[:2000]:
        ekf.predict(imu, traj.dt)
        while fi < len(fixes) and fixes[fi].t <= imu.t + 1e-9:
            ekf.update_gnss_position(fixes[fi].p)
            ekf.update_gnss_velocity(fixes[fi].v)
            fi += 1

    hpl_before, _ = ekf.protection_levels()

    # Run 1000 more epochs without GNSS (outage)
    for imu in imus[2000:3000]:
        ekf.predict(imu, traj.dt)

    hpl_after, _ = ekf.protection_levels()
    assert hpl_after > hpl_before, "HPL should grow during GNSS outage"


def test_velocity_sigma_grows_during_outage(short_traj):
    """Velocity uncertainty should increase when GNSS is unavailable."""
    traj = short_traj
    rng = np.random.default_rng(42)
    clean = perfect_imu(traj)
    imus, _, _ = corrupt_imu(clean, INDUSTRIAL_MEMS, rng, traj.dt)
    fixes = simulate_gnss(traj, SPP, rng)
    cfg = EskfConfig(imu=INDUSTRIAL_MEMS, gnss=SPP)
    ekf = Eskf(Mechanizer(traj.lat0, traj.h0), cfg, traj.initial_state())

    # Converge with GNSS for 2000 epochs
    fi = 0
    for imu in imus[:2000]:
        ekf.predict(imu, traj.dt)
        while fi < len(fixes) and fixes[fi].t <= imu.t + 1e-9:
            ekf.update_gnss_position(fixes[fi].p)
            ekf.update_gnss_velocity(fixes[fi].v)
            fi += 1

    vel_sig_before = ekf.velocity_sigma()

    # Run 1000 more epochs without GNSS (outage)
    for imu in imus[2000:3000]:
        ekf.predict(imu, traj.dt)

    vel_sig_after = ekf.velocity_sigma()
    assert float(np.linalg.norm(vel_sig_after)) > float(np.linalg.norm(vel_sig_before)), \
        "Velocity sigma should grow during GNSS outage"


def test_attitude_sigma_converges_with_gnss(short_traj):
    """Attitude uncertainty should decrease as GNSS updates are applied."""
    traj = short_traj
    rng = np.random.default_rng(50)
    clean = perfect_imu(traj)
    imus, _, _ = corrupt_imu(clean, INDUSTRIAL_MEMS, rng, traj.dt)
    fixes = simulate_gnss(traj, SPP, rng)
    cfg = EskfConfig(imu=INDUSTRIAL_MEMS, gnss=SPP)
    ekf = Eskf(Mechanizer(traj.lat0, traj.h0), cfg, traj.initial_state())

    att_sig_initial = ekf.attitude_sigma()
    assert att_sig_initial[2] > att_sig_initial[0], "Yaw prior should be wider than roll/pitch"

    fi = 0
    for imu in imus[:3000]:
        ekf.predict(imu, traj.dt)
        while fi < len(fixes) and fixes[fi].t <= imu.t + 1e-9:
            ekf.update_gnss_position(fixes[fi].p)
            ekf.update_gnss_velocity(fixes[fi].v)
            fi += 1

    att_sig_after = ekf.attitude_sigma()
    # Yaw sigma should have converged from the 5-degree prior
    assert att_sig_after[2] < att_sig_initial[2], "Yaw sigma should decrease with GNSS aiding"


def test_bias_sigma_decreases_with_aiding(short_traj):
    """Bias uncertainty should shrink as the filter converges with GNSS."""
    traj = short_traj
    rng = np.random.default_rng(51)
    clean = perfect_imu(traj)
    imus, _, _ = corrupt_imu(clean, INDUSTRIAL_MEMS, rng, traj.dt)
    fixes = simulate_gnss(traj, SPP, rng)
    cfg = EskfConfig(imu=INDUSTRIAL_MEMS, gnss=SPP)
    ekf = Eskf(Mechanizer(traj.lat0, traj.h0), cfg, traj.initial_state())

    sig_ba_init, sig_bg_init = ekf.bias_sigma()
    assert sig_ba_init.shape == (3,)
    assert sig_bg_init.shape == (3,)

    fi = 0
    for imu in imus[:3000]:
        ekf.predict(imu, traj.dt)
        while fi < len(fixes) and fixes[fi].t <= imu.t + 1e-9:
            ekf.update_gnss_position(fixes[fi].p)
            ekf.update_gnss_velocity(fixes[fi].v)
            fi += 1

    sig_ba_after, sig_bg_after = ekf.bias_sigma()
    assert float(np.linalg.norm(sig_ba_after)) < float(np.linalg.norm(sig_ba_init)), \
        "Accel bias sigma should decrease with aiding"
    assert float(np.linalg.norm(sig_bg_after)) < float(np.linalg.norm(sig_bg_init)), \
        "Gyro bias sigma should decrease with aiding"


def test_heading_sigma_matches_attitude_yaw(short_traj):
    """heading_sigma() should equal the yaw component of attitude_sigma() in degrees."""
    traj = short_traj
    cfg = EskfConfig(imu=INDUSTRIAL_MEMS, gnss=SPP)
    ekf = Eskf(Mechanizer(traj.lat0, traj.h0), cfg, traj.initial_state())

    # At init, heading_sigma should match the yaw prior (5 degrees)
    hs = ekf.heading_sigma()
    att = ekf.attitude_sigma()
    assert abs(hs - np.degrees(att[2])) < 1e-10
    assert abs(hs - 5.0) < 0.01, f"Expected ~5 deg heading sigma, got {hs:.2f}"


def test_heading_sigma_decreases_with_motion(short_traj):
    """Heading sigma should decrease with GNSS aiding during motion."""
    traj = short_traj
    rng = np.random.default_rng(55)
    clean = perfect_imu(traj)
    imus, _, _ = corrupt_imu(clean, INDUSTRIAL_MEMS, rng, traj.dt)
    fixes = simulate_gnss(traj, SPP, rng)
    cfg = EskfConfig(imu=INDUSTRIAL_MEMS, gnss=SPP)
    ekf = Eskf(Mechanizer(traj.lat0, traj.h0), cfg, traj.initial_state())

    hs_before = ekf.heading_sigma()
    fi = 0
    for imu in imus[:3000]:
        ekf.predict(imu, traj.dt)
        while fi < len(fixes) and fixes[fi].t <= imu.t + 1e-9:
            ekf.update_gnss_position(fixes[fi].p)
            ekf.update_gnss_velocity(fixes[fi].v)
            fi += 1
    hs_after = ekf.heading_sigma()
    assert hs_after < hs_before, "Heading sigma should converge with GNSS aiding"


def test_distance_to_3d():
    """distance_to should compute 3D Euclidean distance."""
    from carcajou.mechanization import NavState
    a = NavState(p=np.array([0.0, 0.0, 0.0]))
    b = NavState(p=np.array([3.0, 4.0, 0.0]))
    assert abs(a.distance_to(b) - 5.0) < 1e-12


def test_distance_to_horizontal():
    """distance_to(horizontal=True) should ignore the down axis."""
    from carcajou.mechanization import NavState
    a = NavState(p=np.array([0.0, 0.0, 0.0]))
    b = NavState(p=np.array([3.0, 4.0, 100.0]))
    assert abs(a.distance_to(b, horizontal=True) - 5.0) < 1e-12
    assert a.distance_to(b, horizontal=False) > 5.0


def test_outage_result_max_drift_pct():
    """max_drift_pct should use max_error_horizontal, not final."""
    from carcajou.benchmark.metrics import OutageResult
    r = OutageResult(
        t_start=0.0, duration=60.0, distance=1000.0,
        final_error_3d=5.0, final_error_horizontal=3.0,
        final_error_vertical=4.0, max_error_horizontal=10.0,
        heading_error_deg=1.0,
    )
    import math
    assert math.isclose(r.drift_pct, 0.3)
    assert math.isclose(r.max_drift_pct, 1.0)
    assert math.isclose(r.vertical_drift_pct, 0.4)  # 4.0 / 1000.0 * 100
    # Short distance should return nan
    r2 = OutageResult(
        t_start=0.0, duration=1.0, distance=0.5,
        final_error_3d=0.1, final_error_horizontal=0.1,
        final_error_vertical=0.0, max_error_horizontal=0.2,
        heading_error_deg=0.0,
    )
    assert math.isnan(r2.max_drift_pct)


def test_gnss_r_full():
    """R_full should be a 6x6 block diagonal of R_position and R_velocity."""
    R = SPP.R_full()
    assert R.shape == (6, 6)
    assert np.allclose(R[0:3, 0:3], SPP.R_position())
    assert np.allclose(R[3:6, 3:6], SPP.R_velocity())
    assert np.allclose(R[0:3, 3:6], np.zeros((3, 3)))
    assert np.allclose(R[3:6, 0:3], np.zeros((3, 3)))


def test_arw_datasheet_units():
    """arw_deg_per_sqrt_hr should round-trip to the datasheet value."""
    import math
    assert math.isclose(CONSUMER_MEMS.arw_deg_per_sqrt_hr, 0.30, rel_tol=1e-6)
    assert math.isclose(INDUSTRIAL_MEMS.arw_deg_per_sqrt_hr, 0.15, rel_tol=1e-6)


def test_vrw_datasheet_units():
    """vrw_m_per_s_per_sqrt_hr should round-trip to the datasheet value."""
    import math
    assert math.isclose(CONSUMER_MEMS.vrw_m_per_s_per_sqrt_hr, 0.10, rel_tol=1e-6)
    assert math.isclose(INDUSTRIAL_MEMS.vrw_m_per_s_per_sqrt_hr, 0.023, rel_tol=1e-6)


def test_position_covariance(short_traj):
    """position_covariance should return the 3x3 position block of P."""
    traj = short_traj
    cfg = EskfConfig(imu=INDUSTRIAL_MEMS, gnss=SPP)
    ekf = Eskf(Mechanizer(traj.lat0, traj.h0), cfg, traj.initial_state())
    Pp = ekf.position_covariance()
    assert Pp.shape == (3, 3)
    # Should be symmetric positive definite at init
    assert np.allclose(Pp, Pp.T)
    assert np.all(np.linalg.eigvalsh(Pp) > 0)
    # Diagonal should match position_sigma squared
    assert np.allclose(np.sqrt(np.diag(Pp)), ekf.position_sigma())
    # Should be a copy, not a view
    Pp[0, 0] = -999.0
    assert ekf.P[0, 0] != -999.0


def test_acceptance_rate(short_traj):
    """acceptance_rate should reflect gate accept/reject counts."""
    traj = short_traj
    rng = np.random.default_rng(60)
    clean = perfect_imu(traj)
    imus, _, _ = corrupt_imu(clean, INDUSTRIAL_MEMS, rng, traj.dt)
    fixes = simulate_gnss(traj, SPP, rng)
    cfg = EskfConfig(imu=INDUSTRIAL_MEMS, gnss=SPP)
    ekf = Eskf(Mechanizer(traj.lat0, traj.h0), cfg, traj.initial_state())

    # Before any updates, rate is nan
    assert np.isnan(ekf.acceptance_rate("gnss"))

    fi = 0
    for imu in imus[:2000]:
        ekf.predict(imu, traj.dt)
        while fi < len(fixes) and fixes[fi].t <= imu.t + 1e-9:
            ekf.update_gnss_position(fixes[fi].p)
            fi += 1

    rate = ekf.acceptance_rate("gnss")
    assert 0.0 <= rate <= 1.0
    assert rate > 0.8, "Most GNSS updates should pass the gate with clean data"


def test_epoch_count(short_traj):
    """epoch_count should track predict() calls."""
    traj = short_traj
    cfg = EskfConfig(imu=INDUSTRIAL_MEMS, gnss=SPP)
    ekf = Eskf(Mechanizer(traj.lat0, traj.h0), cfg, traj.initial_state())
    assert ekf.epoch_count == 0
    imus = perfect_imu(traj)
    for imu in imus[:100]:
        ekf.predict(imu, traj.dt)
    assert ekf.epoch_count == 100


def test_altitude_property():
    """Altitude should be the negation of the NED down component."""
    from carcajou.mechanization import NavState
    state = NavState(p=np.array([100.0, 200.0, -50.0]))
    assert abs(state.altitude - 50.0) < 1e-12
    state2 = NavState(p=np.array([0.0, 0.0, 10.0]))
    assert abs(state2.altitude - (-10.0)) < 1e-12


def test_quaternion_property():
    """NavState.quaternion should return a unit quaternion matching the DCM."""
    from carcajou.mechanization import NavState
    R = euler_to_dcm(0.1, -0.2, 1.5)
    state = NavState(R=R)
    q = state.quaternion
    assert q.shape == (4,)
    assert abs(np.linalg.norm(q) - 1.0) < 1e-12
    R_back = quaternion_to_dcm(q)
    assert np.allclose(R, R_back, atol=1e-12)


def test_speed_3d():
    """speed_3d should include the vertical component."""
    from carcajou.mechanization import NavState
    state = NavState(v=np.array([3.0, 4.0, 5.0]))
    import math
    assert math.isclose(state.speed, 5.0)  # horizontal only: sqrt(9+16)
    assert math.isclose(state.speed_3d, math.sqrt(50.0))  # 3D: sqrt(9+16+25)


def test_body_velocity_property():
    """Body velocity should correctly transform nav-frame velocity."""
    from carcajou.mechanization import NavState

    # Vehicle heading 45 deg (NE), moving at 10 m/s in that direction
    yaw = np.pi / 4
    R = euler_to_dcm(0.0, 0.0, yaw)
    v_nav = np.array([10.0 / np.sqrt(2), 10.0 / np.sqrt(2), 0.0])

    state = NavState(v=v_nav, R=R)
    v_body = state.body_velocity()

    # In body frame: should be purely forward (~10 m/s)
    assert abs(v_body[0] - 10.0) < 1e-9, "Forward velocity should be 10 m/s"
    assert abs(v_body[1]) < 1e-9, "Right velocity should be zero"
    assert abs(v_body[2]) < 1e-9, "Down velocity should be zero"


def test_interpolate_endpoints():
    """interpolate at alpha=0 and alpha=1 should return self and other."""
    from carcajou.mechanization import NavState

    R1 = euler_to_dcm(0.1, -0.2, 0.5)
    R2 = euler_to_dcm(-0.1, 0.3, 1.8)
    a = NavState(t=0.0, p=np.array([1.0, 2.0, 3.0]),
                 v=np.array([4.0, 5.0, 6.0]), R=R1)
    b = NavState(t=1.0, p=np.array([10.0, 20.0, 30.0]),
                 v=np.array([7.0, 8.0, 9.0]), R=R2)

    s0 = a.interpolate(b, 0.0)
    assert np.allclose(s0.p, a.p)
    assert np.allclose(s0.v, a.v)
    assert np.allclose(s0.R, a.R, atol=1e-12)
    assert abs(s0.t - a.t) < 1e-12

    s1 = a.interpolate(b, 1.0)
    assert np.allclose(s1.p, b.p)
    assert np.allclose(s1.v, b.v)
    assert np.allclose(s1.R, b.R, atol=1e-10)
    assert abs(s1.t - b.t) < 1e-12


def test_interpolate_midpoint():
    """interpolate at alpha=0.5 should give the midpoint."""
    from carcajou.mechanization import NavState

    a = NavState(t=0.0, p=np.array([0.0, 0.0, 0.0]),
                 v=np.array([0.0, 0.0, 0.0]))
    b = NavState(t=2.0, p=np.array([10.0, 20.0, 0.0]),
                 v=np.array([4.0, 6.0, 0.0]))

    mid = a.interpolate(b, 0.5)
    assert np.allclose(mid.p, [5.0, 10.0, 0.0])
    assert np.allclose(mid.v, [2.0, 3.0, 0.0])
    assert abs(mid.t - 1.0) < 1e-12


def test_nees_with_true_state(short_traj):
    """NEES should be bounded for a well-tuned filter with GNSS."""
    traj = short_traj
    rng = np.random.default_rng(70)
    clean = perfect_imu(traj)
    imus, _, _ = corrupt_imu(clean, INDUSTRIAL_MEMS, rng, traj.dt)
    fixes = simulate_gnss(traj, SPP, rng)
    cfg = EskfConfig(imu=INDUSTRIAL_MEMS, gnss=SPP)
    ekf = Eskf(Mechanizer(traj.lat0, traj.h0), cfg, traj.initial_state())

    fi = 0
    for imu in imus[:3000]:
        ekf.predict(imu, traj.dt)
        while fi < len(fixes) and fixes[fi].t <= imu.t + 1e-9:
            ekf.update_gnss_position(fixes[fi].p)
            ekf.update_gnss_velocity(fixes[fi].v)
            fi += 1

    nees = ekf.nees(traj.p[3000], traj.v[3000])
    assert "position" in nees
    assert "velocity" in nees
    assert "combined" in nees
    # For a consistent filter, NEES(pos) ~ chi2(3), so mean=3.
    # With one sample, just check it's not absurdly large.
    assert nees["position"] < 50.0, (
        f"Position NEES {nees['position']:.1f} too large"
    )
    assert nees["velocity"] < 50.0, (
        f"Velocity NEES {nees['velocity']:.1f} too large"
    )
    assert nees["combined"] > 0.0


def test_meets_budget_pass():
    """OutageResult that is within budget should pass."""
    from carcajou.benchmark.metrics import OutageResult
    r = OutageResult(
        t_start=0.0, duration=60.0, distance=1000.0,
        final_error_3d=5.0, final_error_horizontal=3.0,
        final_error_vertical=4.0, max_error_horizontal=5.0,
        heading_error_deg=0.5,
    )
    # drift = 0.3%, heading = 0.5 deg — well within defaults
    assert r.meets_budget()
    assert r.meets_budget(drift_pct=0.5, heading_deg=1.0)


def test_meets_budget_drift_fail():
    """Outage that exceeds drift budget should fail."""
    from carcajou.benchmark.metrics import OutageResult
    r = OutageResult(
        t_start=0.0, duration=60.0, distance=1000.0,
        final_error_3d=15.0, final_error_horizontal=12.0,
        final_error_vertical=4.0, max_error_horizontal=15.0,
        heading_error_deg=0.5,
    )
    # drift = 1.2%, exceeds the default 1% budget
    assert not r.meets_budget(drift_pct=1.0)
    # But passes a looser budget
    assert r.meets_budget(drift_pct=2.0)


def test_meets_budget_heading_fail():
    """Outage that exceeds heading budget should fail."""
    from carcajou.benchmark.metrics import OutageResult
    r = OutageResult(
        t_start=0.0, duration=60.0, distance=1000.0,
        final_error_3d=5.0, final_error_horizontal=3.0,
        final_error_vertical=4.0, max_error_horizontal=5.0,
        heading_error_deg=3.5,
    )
    assert not r.meets_budget(heading_deg=2.0)
    assert r.meets_budget(heading_deg=5.0)


def test_meets_budget_max_error_cap():
    """max_error_m hard cap should reject even if drift-% is OK."""
    from carcajou.benchmark.metrics import OutageResult
    r = OutageResult(
        t_start=0.0, duration=60.0, distance=10000.0,
        final_error_3d=8.0, final_error_horizontal=6.0,
        final_error_vertical=4.0, max_error_horizontal=7.0,
        heading_error_deg=0.5,
    )
    # drift = 0.06% — great — but absolute error is 6 m
    assert r.meets_budget()  # no cap, passes
    assert not r.meets_budget(max_error_m=5.0)  # 6 > 5
    assert r.meets_budget(max_error_m=10.0)


def test_meets_budget_fails_on_nan_errors():
    """A window with NaN errors must not count as meeting the budget."""
    from carcajou.benchmark.metrics import OutageResult
    nan = float("nan")
    ok = dict(
        t_start=0.0, duration=60.0, distance=1000.0,
        final_error_3d=5.0, final_error_horizontal=3.0,
        final_error_vertical=4.0, max_error_horizontal=5.0,
        heading_error_deg=0.5,
    )
    assert OutageResult(**ok).meets_budget()
    assert not OutageResult(**{**ok, "final_error_horizontal": nan}).meets_budget()
    assert not OutageResult(**{**ok, "heading_error_deg": nan}).meets_budget()
    assert not OutageResult(**{**ok, "final_error_horizontal": nan}).meets_budget(
        max_error_m=10.0
    )


def test_summarize_budget_pass_rate():
    """summarize should include budget_pass_rate and vertical_err_m_p95."""
    from carcajou.benchmark.metrics import OutageResult, summarize

    good = OutageResult(
        t_start=0.0, duration=60.0, distance=1000.0,
        final_error_3d=5.0, final_error_horizontal=3.0,
        final_error_vertical=2.0, max_error_horizontal=5.0,
        heading_error_deg=0.5,
    )
    bad = OutageResult(
        t_start=60.0, duration=60.0, distance=1000.0,
        final_error_3d=20.0, final_error_horizontal=18.0,
        final_error_vertical=8.0, max_error_horizontal=20.0,
        heading_error_deg=4.0,
    )
    s = summarize([good, bad])
    assert s["n_windows"] == 2.0
    # good passes default budget (0.3% drift, 0.5 deg heading)
    # bad fails (1.8% drift, 4 deg heading)
    assert s["budget_pass_rate"] == 0.5
    assert "vertical_err_m_p95" in s
    assert s["vertical_err_m_p95"] > 0.0

    # All pass with a loose budget
    s2 = summarize(
        [good, bad],
        drift_budget_pct=5.0,
        heading_budget_deg=10.0,
    )
    assert s2["budget_pass_rate"] == 1.0


def test_course_over_ground_matches_heading_straight():
    """COG should match heading when vehicle moves in the direction it faces."""
    import math

    from carcajou.mechanization import NavState

    # Vehicle heading east (yaw=90 deg), moving east at 10 m/s
    yaw = np.pi / 2
    R = euler_to_dcm(0.0, 0.0, yaw)
    v_nav = np.array([0.0, 10.0, 0.0])  # pure east in NED
    state = NavState(v=v_nav, R=R)
    assert math.isclose(state.course_over_ground, 90.0, abs_tol=1e-8)
    assert math.isclose(state.heading, 90.0, abs_tol=0.1)


def test_course_over_ground_nan_when_stopped():
    """COG should be NaN when the vehicle is nearly stationary."""
    import math

    from carcajou.mechanization import NavState

    state = NavState(v=np.array([0.01, 0.01, 0.0]))
    assert math.isnan(state.course_over_ground)


def test_course_over_ground_differs_from_heading_with_sideslip():
    """COG and heading should differ when the vehicle has sideslip."""
    from carcajou.mechanization import NavState

    # Vehicle heading north (yaw=0) but moving northeast
    R = euler_to_dcm(0.0, 0.0, 0.0)
    v_nav = np.array([10.0, 10.0, 0.0])  # NE in NED
    state = NavState(v=v_nav, R=R)
    # Heading is 0 deg (north), COG is 45 deg (northeast)
    assert abs(state.heading) < 1.0
    assert abs(state.course_over_ground - 45.0) < 1e-8


def test_horizontal_distance_from_origin():
    """horizontal_distance_from_origin should ignore the down component."""
    from carcajou.mechanization import NavState

    state = NavState(p=np.array([3.0, 4.0, -100.0]))
    assert abs(state.horizontal_distance_from_origin - 5.0) < 1e-12


def test_noise_equivalent_angle():
    """noise_equivalent_angle should equal arw * sqrt(dt)."""
    dt = 0.01  # 100 Hz
    expected = CONSUMER_MEMS.arw * np.sqrt(dt)
    assert abs(CONSUMER_MEMS.noise_equivalent_angle(dt) - expected) < 1e-15
