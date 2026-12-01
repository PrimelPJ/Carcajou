"""Sensor error models.

The IMU grades below are representative datasheet figures, not any one
vendor's part. They exist so the outage benchmark can answer the question that
actually matters commercially: *how cheap can the inertial sensor be and still
hold the drift budget when GNSS drops out?*
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "ImuSpec",
    "GnssSpec",
    "CONSUMER_MEMS",
    "AUTOMOTIVE_MEMS",
    "INDUSTRIAL_MEMS",
    "MARINE_MEMS",
    "AVIATION_MEMS",
    "TACTICAL",
    "IMU_GRADES",
    "SPP",
    "RTK",
    "SBAS",
    "URBAN",
    "SPP_GM",
    "URBAN_GM",
    "NAVIGATION",
    "PPP",
    "DEGRADED",
    "GNSS_GRADES",
]

DEG = np.pi / 180.0
HR = 3600.0


@dataclass(frozen=True)
class ImuSpec:
    """Stochastic error model for a single IMU grade.

    Attributes
    ----------
    arw : angle random walk, rad/s/sqrt(Hz) (gyro white noise density)
    vrw : velocity random walk, m/s^2/sqrt(Hz) (accel white noise density)
    bi_g, bi_a : in-run bias instability, rad/s and m/s^2
    tau_g, tau_a : Gauss-Markov correlation times, s
    b0_g, b0_a : one-sigma turn-on bias, rad/s and m/s^2
    """

    name: str
    arw: float
    vrw: float
    bi_g: float
    bi_a: float
    tau_g: float
    tau_a: float
    b0_g: float
    b0_a: float
    # Scale-factor 1-sigma (dimensionless; 0.01 = 1 %). Not injected by the
    # simulator unless asked (corrupt_imu(..., inject_scale=True)), so every
    # table produced before Phase 3 is unchanged. Values are datasheet-typical
    # per grade and are what the 24-state extension estimates.
    sf_a: float = 0.0
    sf_g: float = 0.0

    @property
    def arw_deg_per_sqrt_hr(self) -> float:
        """ARW in datasheet units (deg/sqrt(hr)).

        Datasheets quote gyro white noise as angle random walk in
        deg/sqrt(hr), but the filter works in rad/s/sqrt(Hz).  This
        converts back so a printed spec table matches the datasheet.
        """
        return self.arw * 60.0 / DEG

    @property
    def vrw_m_per_s_per_sqrt_hr(self) -> float:
        """VRW in datasheet units (m/s/sqrt(hr))."""
        return self.vrw * 60.0

    @property
    def bias_stability_ratio(self) -> float:
        """Ratio of gyro to accelerometer bias instability (rad/s) / (m/s^2).

        Values > 1 indicate a gyro-dominant bias profile; values < 1 indicate
        an accel-dominant one. Useful for quickly comparing sensor grades when
        targeting a specific outage-drift budget.
        """
        return self.bi_g / self.bi_a

    def process_noise(self) -> np.ndarray:
        """Continuous-time process-noise PSD for ``[n_a, n_g, w_ba, w_bg]``."""
        # Gauss-Markov driving PSD that yields the specified steady-state sigma.
        q_ba = 2.0 * self.bi_a**2 / self.tau_a
        q_bg = 2.0 * self.bi_g**2 / self.tau_g
        return np.diag(
            np.concatenate(
                [
                    np.full(3, self.vrw**2),
                    np.full(3, self.arw**2),
                    np.full(3, q_ba),
                    np.full(3, q_bg),
                ]
            )
        )

    def noise_equivalent_angle(self, dt: float) -> float:
        """One-sigma angle noise per sample in radians.

        For a gyro with angle random walk ``arw`` (rad/s/sqrt(Hz)),
        the white-noise contribution to a single sample of duration
        *dt* seconds is ``arw * sqrt(dt)``.  This is handy for sanity-
        checking whether the attitude covariance growth matches the
        sensor spec.
        """
        return self.arw * np.sqrt(dt)


# Consumer MEMS: the phone/dashcam class part. This is the hard case, and the
# one that makes the sensor-fusion argument, because it cannot hold 1% alone.
CONSUMER_MEMS = ImuSpec(
    name="consumer-mems",
    arw=0.30 * DEG / 60.0,  # 0.30 deg/sqrt(hr) -> rad/s/sqrt(Hz)
    vrw=0.10 / 60.0,  # 0.10 m/s/sqrt(hr) -> m/s^2/sqrt(Hz)
    bi_g=15.0 * DEG / HR,
    bi_a=0.5e-3 * 9.81,
    tau_g=300.0,
    tau_a=300.0,
    sf_a=0.008,
    sf_g=0.005,
    b0_g=200.0 * DEG / HR,
    b0_a=15.0e-3 * 9.81,
)

# Automotive MEMS: AEC-Q100-qualified parts (e.g. Bosch SMI540, TDK ICM-42688)
# used in ADAS and robotics platforms. Bridges the gap between consumer and
# industrial grades in both performance and operating temperature range.
AUTOMOTIVE_MEMS = ImuSpec(
    name="automotive-mems",
    arw=0.20 * DEG / 60.0,
    vrw=0.05 / 60.0,
    bi_g=8.0 * DEG / HR,
    bi_a=0.15e-3 * 9.81,
    tau_g=400.0,
    tau_a=400.0,
    sf_a=0.004,
    sf_g=0.003,
    b0_g=60.0 * DEG / HR,
    b0_a=5.0e-3 * 9.81,
)

# Industrial / automotive MEMS, the grade Gulo-Gulo-class systems actually ship.
INDUSTRIAL_MEMS = ImuSpec(
    name="industrial-mems",
    arw=0.15 * DEG / 60.0,
    vrw=0.023 / 60.0,
    bi_g=2.0 * DEG / HR,
    bi_a=0.036e-3 * 9.81,
    tau_g=600.0,
    tau_a=600.0,
    sf_a=0.002,
    sf_g=0.001,
    b0_g=20.0 * DEG / HR,
    b0_a=2.0e-3 * 9.81,
)

# Marine / UAV grade: vibration-isolated MEMS units found in AUVs, USVs,
# and fixed-wing UAVs. Sits between industrial and tactical in both price
# and performance.
MARINE_MEMS = ImuSpec(
    name="marine-mems",
    arw=0.07 * DEG / 60.0,
    vrw=0.015 / 60.0,
    bi_g=0.8 * DEG / HR,
    bi_a=0.025e-3 * 9.81,
    tau_g=1200.0,
    tau_a=1200.0,
    sf_a=0.0008,
    sf_g=0.0005,
    b0_g=5.0 * DEG / HR,
    b0_a=1.0e-3 * 9.81,
)

# Aviation-grade MEMS: vibration-isolated units found in fixed-wing UAVs and
# light aircraft (e.g. Honeywell HG4930, ADIS16500 series). Sits between
# marine and tactical in performance and price.
AVIATION_MEMS = ImuSpec(
    name="aviation-mems",
    arw=0.04 * DEG / 60.0,
    vrw=0.010 / 60.0,
    bi_g=0.5 * DEG / HR,
    bi_a=0.015e-3 * 9.81,
    tau_g=1800.0,
    tau_a=1800.0,
    sf_a=0.0005,
    sf_g=0.0002,
    b0_g=2.0 * DEG / HR,
    b0_a=0.8e-3 * 9.81,
)

# Tactical grade, for the upper bound on what money buys.
TACTICAL = ImuSpec(
    name="tactical",
    arw=0.02 * DEG / 60.0,
    vrw=0.008 / 60.0,
    bi_g=0.3 * DEG / HR,
    bi_a=0.010e-3 * 9.81,
    tau_g=3600.0,
    tau_a=3600.0,
    sf_a=0.0003,
    sf_g=0.0001,
    b0_g=1.0 * DEG / HR,
    b0_a=0.5e-3 * 9.81,
)

IMU_GRADES = {
    s.name: s
    for s in (CONSUMER_MEMS, AUTOMOTIVE_MEMS, INDUSTRIAL_MEMS, MARINE_MEMS, AVIATION_MEMS, TACTICAL)
}


@dataclass(frozen=True)
class GnssSpec:
    """GNSS receiver error model.

    Attributes
    ----------
    name : str
        Grade identifier used as a dict key in ``GNSS_GRADES``.
    sigma_horizontal : float
        White-noise 1-sigma horizontal position error, metres.
    sigma_vertical : float
        White-noise 1-sigma vertical position error, metres.
    sigma_velocity : float
        Doppler-derived velocity 1-sigma, m/s.
    rate_hz : float
        Measurement update rate, Hz. Default 10 Hz (typical automotive GNSS).
    sigma_gm : float
        1-sigma of the time-correlated (Gauss-Markov) position error component.
        Zero by default so existing tables are unaffected.
    tau_gm : float
        Gauss-Markov correlation time, seconds. Default 45 s (typical multipath).
    """

    name: str
    sigma_horizontal: float  # m, 1-sigma
    sigma_vertical: float  # m, 1-sigma
    sigma_velocity: float  # m/s, 1-sigma (Doppler-derived)
    rate_hz: float = 10.0
    # First-order Gauss-Markov position error (multipath-like). Zero by
    # default so existing rows are untouched; the *_GM variants below carry a
    # realistic split of the same total error budget into white + correlated.
    sigma_gm: float = 0.0  # m, 1-sigma of the correlated component
    tau_gm: float = 45.0  # s, correlation time

    def R_position(self) -> np.ndarray:
        return np.diag(
            [self.sigma_horizontal**2, self.sigma_horizontal**2, self.sigma_vertical**2]
        )

    def R_velocity(self) -> np.ndarray:
        return np.eye(3) * self.sigma_velocity**2

    def R_full(self) -> np.ndarray:
        """Block-diagonal 6x6 measurement noise for combined position+velocity.

        Stacks ``R_position()`` and ``R_velocity()`` into a single matrix,
        convenient when a caller processes both GNSS measurements at once.
        """
        R = np.zeros((6, 6))
        R[0:3, 0:3] = self.R_position()
        R[3:6, 3:6] = self.R_velocity()
        return R


SPP = GnssSpec("spp", 2.5, 4.5, 0.10)  # single-point, open sky
RTK = GnssSpec("rtk", 0.02, 0.03, 0.01)  # fixed-ambiguity RTK
SBAS = GnssSpec("sbas", 1.0, 1.5, 0.08)  # satellite-based augmentation (WAAS/EGNOS)
URBAN = GnssSpec("urban", 8.0, 15.0, 0.35)  # multipath-degraded urban canyon

# Same total horizontal error budget as SPP/URBAN, split into a white part
# and a time-correlated part. sqrt(1.2^2 + 2.2^2) ~ 2.5, matching SPP.
SPP_GM = GnssSpec("spp-gm", 1.2, 2.2, 0.10, sigma_gm=2.2)
URBAN_GM = GnssSpec("urban-gm", 3.5, 7.0, 0.35, sigma_gm=7.2)

# Precise Point Positioning: no base station, ~0.1-0.2 m horizontal accuracy
# after convergence. Sits between SBAS and RTK; common in survey-grade and
# high-end automotive receivers.
PPP = GnssSpec("ppp", 0.15, 0.25, 0.04)

# Dual-frequency survey-grade receiver; provides an accuracy upper bound
# comparable to the tactical IMU tier in IMU_QUALITY_TIERS.
NAVIGATION = GnssSpec("navigation", 0.05, 0.10, 0.005, rate_hz=20.0)

# Degraded signal: heavy attenuation (parking structure entrance, underpass,
# tunnel approach). Receiver still outputs a fix but accuracy collapses; models
# the transition zone before a full GNSS outage.
DEGRADED = GnssSpec("degraded", 20.0, 35.0, 1.5, rate_hz=5.0)

# Suburban environment: scattered trees, low-rise buildings, occasional
# overhead obstructions. Fills the gap between SBAS and URBAN for a typical
# neighbourhood drive with a consumer-grade receiver.
SUBURBAN = GnssSpec("suburban", 3.0, 5.0, 0.18)

GNSS_GRADES = {
    s.name: s
    for s in (SPP, RTK, SBAS, SUBURBAN, URBAN, SPP_GM, URBAN_GM, PPP, NAVIGATION, DEGRADED)
}


# IMU quality tiers for quick configuration.
# Values are approximate and representative of each grade.
IMU_QUALITY_TIERS = {
    "consumer": {
        "arw": 0.3,      # deg/sqrt(hr)
        "vrw": 0.1,      # m/s/sqrt(hr)
        "b0_g": 10.0,    # deg/hr, gyro bias instability
        "b0_a": 0.5,     # mg, accel bias instability
    },
    "industrial": {
        "arw": 0.05,
        "vrw": 0.02,
        "b0_g": 1.0,
        "b0_a": 0.1,
    },
    "tactical": {
        "arw": 0.005,
        "vrw": 0.005,
        "b0_g": 0.1,
        "b0_a": 0.025,
    },
    "navigation": {
        "arw": 0.001,
        "vrw": 0.001,
        "b0_g": 0.01,
        "b0_a": 0.01,
    },
    "marine": {
        "arw": 0.003,
        "vrw": 0.003,
        "b0_g": 0.05,
        "b0_a": 0.05,
    },
}
