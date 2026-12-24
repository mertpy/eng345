\# Data Dictionary



Source: Kaggle, CareerCon 2019 - Help Navigate Robots

https://www.kaggle.com/c/career-con-2019/data





\## 1. data/raw/X\_train.csv (487,680 rows, 13 columns)



One row is one sensor reading. Every series has 128 readings.



| Column | Description |

|---|---|

| row\_id | Row name: series\_id + measurement\_number |

| series\_id | Series number (0 to 3809) |

| measurement\_number | Position of the reading in the series (0 to 127) |

| orientation\_X, Y, Z, W | Direction of the sensor (quaternion) |

| angular\_velocity\_X, Y, Z | Rotation speed around each axis |

| linear\_acceleration\_X, Y, Z | Acceleration along each axis |



\## 2. data/raw/y\_train.csv (3,810 rows, 3 columns)



One row is one series.



| Column | Description |

|---|---|

| series\_id | Series number, links to X\_train.csv |

| group\_id | Recording session (73 sessions) |

| surface | Floor type, the label we predict (9 classes) |



Number of series per class: concrete 779, soft\_pvc 732, wood 607, tiled 514,

fine\_concrete 363, hard\_tiles\_large\_space 308, soft\_tiles 297, carpet 189,

hard\_tiles 21.



\## 3. data/processed/features.csv (3,810 rows, 111 columns)



One row is one series: `series\_id`, `group\_id`, `surface` and 108 features.

Feature names have the form `channel\_\_feature`, e.g. `linear\_acceleration\_Z\_\_std`.



The 8 channels are the 3 angular velocities, the 3 linear accelerations and

their magnitudes (`angular\_velocity\_mag`, `linear\_acceleration\_mag`).



| Group | Features | Count |

|---|---|---|

| Statistical | mean, std, min, max, range, skew, kurtosis | 56 |

| Variation | jerk (std of successive differences), zero\_cross (zero crossings of the mean-removed signal) | 16 |

| Frequency | dom\_freq (dominant frequency), band\_low, band\_mid, band\_high (share of energy per band) | 32 |

| Orientation variation | std and jerk of roll and pitch | 4 |



The absolute orientation is not used as a feature, because it identifies the

recording session and not the surface.

