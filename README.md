# Results: antenna activation for solar-powered massive MIMO roadside stations on rural bus corridors

Simulation results and figures that accompany the manuscript
"Mobility- and Channel-Prediction-Aware Antenna Activation for Solar-Powered Massive MIMO Roadside Stations on Rural Bus Corridors"
by Hesanth Kumar Athikesavan and S. G. Hymlin Rose.

This repository contains the simulation code and results used in the paper.

## Contents

| File or folder | What it holds |
|---|---|
| `figures/` | Figures 1 to 4 of the paper (PNG at 600 dpi and PDF). |
| `results/colab_outputs/final_run_output.txt` | Main 30-site comparison at 20, 40, 60 and 80 km/h with paired tests (paper Tables 3 to 5). |
| `results/colab_outputs/prediction_nmse_run_output.txt` | Channel prediction error, outdated channel against Kalman (Table 2). |
| `results/colab_outputs/robustness_run_output.txt` | GPS-distance baseline, path-loss error, arrival-estimate error, power model (Tables 8 to 10). |
| `results/colab_outputs/mismatch_run_output.txt` | Controller with a wrong outage table (Table 11). |
| `results/colab_outputs/solar_real_output.txt` | Real hourly solar data from NASA POWER, 2020 (Tables 6 and 7). Transcribed from the author's run. |
| `results/per_site_results.csv` | One row per site and setting (columns below). |
| `results/outage_tables.npz` | The outage tables used by the controller. |

## per_site_results.csv

| Column | Meaning |
|---|---|
| `experiment` | `main`, `robustness` or `table_mismatch` |
| `setting` | speed and battery, or the tested error or power model, or the table error |
| `policy` | `Fixed_8`, `Fixed_16`, `Fixed_32`, `Fixed_64`, `Adaptive_outdated`, `Proposed_Kalman`, `Oracle`, `Reactive`, `GPS-distance_Kalman` |
| `site` | simulated roadside site (0 to 29; 0 to 9 for the power-model test) |
| `energy_kWh_per_day` | station energy per day |
| `outage_percent` | share of bus-seconds with SINR below 10 dB, including time without power |
| `no_power_hours_per_day` | hours per day with an empty battery |
| `mean_active_antennas` | mean number of active antennas while buses are served |
| `antenna_switches_per_day` | number of changes of the active array size per day |

Each value is the mean over 3 simulated days at that site. Real-solar-data results are in the text summary only.

## outage_tables.npz

Arrays of shape (2, 2, 3, 7, 4) with axes: channel information (0 outdated, 1 Kalman-predicted), line-of-sight state (0 NLOS, 1 LOS),
number of buses minus one, path-loss bin (90, 100, 108, 114, 120, 126, 132 dB) and array size (8, 16, 32, 64 antennas).
Each entry is the probability that a bus link has SINR below 10 dB. Keys `tab_v20` to `tab_v80` are tables built for 20 to 80 km/h;
keys starting with `tabmm_` are the deliberately wrong tables of the mismatch test.

## Main settings

3.5 GHz carrier, 20 MHz bandwidth, 10 W downlink power, up to 64 antennas, 3 buses served at once, SINR target 10 dB, outage limit 5%,
buses every 20 minutes per direction at 40 km/h unless stated, 600 W solar peak and 3 kWh battery unless stated.
Power values (100 W fixed, 3 W per antenna chain, 20 W sleep) are assumptions. Path loss, line-of-sight probability and shadowing follow the
3GPP TR 38.901 rural macro scenario; small-scale fading is a simplified model. See the paper for details and limitations.

## Notes

Results were produced on Google Colab. A few worst-site values can differ by 0.01 between platforms because of numerical differences;
the paper reports the Colab values in `results/colab_outputs/`.

NASA POWER data (https://power.larc.nasa.gov/) were used for the real-solar-data test; the downloaded file is not included.
## Copyright
© 2026 Hesanth Kumar A and S. G. Hymlin Rose. All rights reserved.
No reuse or redistribution without written permission from the authors.
