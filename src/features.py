"""Preprocessing and feature extraction for IMU-based surface classification.

Team Inertia - ENG345 term project (Package 2: preprocessing & feature engineering).

Pipeline
--------
raw rows (128 per series)
  -> add_euler_and_magnitudes()   quaternion -> roll/pitch/yaw, |gyro|, |acc|
  -> extract_features()           one series -> one feature dictionary
  -> build_feature_table()        all series -> one row each

Absolute orientation (raw quaternion, yaw, mean roll/pitch) is deliberately NOT
used as a feature: it identifies the recording session, not the surface.
"""
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from scipy.stats import kurtosis, skew

QUAT_COLS = ["orientation_X", "orientation_Y", "orientation_Z", "orientation_W"]
GYRO_COLS = [f"angular_velocity_{a}" for a in "XYZ"]
ACC_COLS = [f"linear_acceleration_{a}" for a in "XYZ"]
MAG_COLS = ["angular_velocity_mag", "linear_acceleration_mag"]
SIGNAL_CHANNELS = GYRO_COLS + ACC_COLS + MAG_COLS  # 8 channels, full feature set
ANGLE_CHANNELS = ["roll", "pitch"]                 # only std + jerk (no absolute level)

# Frequency bands in cycles per sample (Nyquist = 0.5), edges (lo, hi]
BANDS = {"low": (0.0, 0.1), "mid": (0.1, 0.3), "high": (0.3, 0.5)}

STAT_NAMES = ["mean", "std", "min", "max", "range", "skew", "kurtosis"]
VARIATION_NAMES = ["jerk", "zero_cross"]
FREQ_NAMES = ["dom_freq", "band_low", "band_mid", "band_high"]
ID_COLS = ["series_id", "group_id", "surface"]


def add_euler_and_magnitudes(df):
    """Sort rows, convert quaternions to Euler angles (deg) and add |gyro|, |acc|."""
    df = df.sort_values(["series_id", "measurement_number"]).reset_index(drop=True)
    # scipy expects scalar-last (x, y, z, w), which matches orientation_X/Y/Z/W
    angles = Rotation.from_quat(df[QUAT_COLS].to_numpy()).as_euler("xyz", degrees=True)
    df[["roll", "pitch", "yaw"]] = angles
    df["angular_velocity_mag"] = np.sqrt((df[GYRO_COLS] ** 2).sum(axis=1))
    df["linear_acceleration_mag"] = np.sqrt((df[ACC_COLS] ** 2).sum(axis=1))
    return df


def spectrum_features(x):
    """Dominant frequency and relative band energies of the mean-removed signal."""
    power = np.abs(np.fft.rfft(x - x.mean())) ** 2
    freqs = np.fft.rfftfreq(len(x), d=1.0)
    power, freqs = power[1:], freqs[1:]  # drop the DC bin
    total = power.sum()
    out = {"dom_freq": freqs[power.argmax()] if total > 0 else 0.0}
    for name, (lo, hi) in BANDS.items():
        band = power[(freqs > lo) & (freqs <= hi)].sum()
        out[f"band_{name}"] = band / total if total > 0 else 0.0
    return out


def channel_features(x):
    """13 features for one channel of one series (statistics, variation, frequency)."""
    xc = x - x.mean()
    f = {"mean": x.mean(), "std": x.std(ddof=1), "min": x.min(), "max": x.max(),
         "range": x.max() - x.min(), "skew": skew(x), "kurtosis": kurtosis(x),
         "jerk": np.diff(x).std(ddof=1),
         "zero_cross": np.count_nonzero(np.diff(np.signbit(xc)))}
    f.update(spectrum_features(x))
    return {k: (0.0 if np.isnan(v) else float(v)) for k, v in f.items()}


def extract_features(series_df):
    """Turn one series (128 rows) into a flat dict of 108 features."""
    feats = {}
    for ch in SIGNAL_CHANNELS:
        for name, value in channel_features(series_df[ch].to_numpy()).items():
            feats[f"{ch}__{name}"] = value
    for ang in ANGLE_CHANNELS:  # roll/pitch: variation only, never the absolute level
        a = np.degrees(np.unwrap(np.radians(series_df[ang].to_numpy())))
        feats[f"{ang}__std"] = a.std(ddof=1)
        feats[f"{ang}__jerk"] = np.diff(a).std(ddof=1)
    return feats


def build_feature_table(df):
    """df: output of add_euler_and_magnitudes merged with labels. One row per series."""
    rows = {sid: extract_features(g) for sid, g in df.groupby("series_id", sort=True)}
    feats = pd.DataFrame.from_dict(rows, orient="index")
    feats.index.name = "series_id"
    meta = df.drop_duplicates("series_id").set_index("series_id")[["group_id", "surface"]]
    return meta.join(feats).reset_index()


def feature_group(name):
    """Map a feature column name to its group (used for Table 2)."""
    if name.startswith(tuple(ANGLE_CHANNELS)):
        return "Orientation variation"
    suffix = name.split("__")[1]
    if suffix in STAT_NAMES:
        return "Statistical"
    if suffix in VARIATION_NAMES:
        return "Variation (jerk, zero-crossing)"
    return "Frequency (FFT)"
