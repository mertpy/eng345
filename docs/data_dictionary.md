# Data Dictionary

Source: Kaggle, CareerCon 2019 - Help Navigate Robots
https://www.kaggle.com/c/career-con-2019/data


## 1. data/raw/X_train.csv (487,680 rows, 13 columns)

One row is one sensor reading. Every series has 128 readings.

| Column | Description |
|---|---|
| row_id | Row name: series_id + measurement_number |
| series_id | Series number (0 to 3809) |
| measurement_number | Position of the reading in the series (0 to 127) |
| orientation_X, Y, Z, W | Direction of the sensor (quaternion) |
| angular_velocity_X, Y, Z | Rotation speed around each axis |
| linear_acceleration_X, Y, Z | Acceleration along each axis |

## 2. data/raw/y_train.csv (3,810 rows, 3 columns)

One row is one series.

| Column | Description |
|---|---|
| series_id | Series number, links to X_train.csv |
| group_id | Recording session (73 sessions) |
| surface | Floor type, the label we predict (9 classes) |

Number of series per class: concrete 779, soft_pvc 732, wood 607, tiled 514,
fine_concrete 363, hard_tiles_large_space 308, soft_tiles 297, carpet 189,
hard_tiles 21.

## 3. data/processed/features.csv (3,810 rows, 111 columns)

One row is one series: `series_id`, `group_id`, `surface` and 108 features.
Feature names have the form `channel__feature`, e.g. `linear_acceleration_Z__std`.

The 8 channels are the 3 angular velocities, the 3 linear accelerations and
their magnitudes (`angular_velocity_mag`, `linear_acceleration_mag`).

| Group | Features | Count |
|---|---|---|
| Statistical | mean, std, min, max, range, skew, kurtosis | 56 |
| Variation | jerk (std of successive differences), zero_cross (zero crossings of the mean-removed signal) | 16 |
| Frequency | dom_freq (dominant frequency), band_low, band_mid, band_high (share of energy per band) | 32 |
| Orientation variation | std and jerk of roll and pitch | 4 |

The absolute orientation is not used as a feature, because it identifies the
recording session and not the surface.
