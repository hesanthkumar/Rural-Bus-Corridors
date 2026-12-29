"""Collect the saved per-site result files (.npy) into readable files.

Usage (Colab or a PC):
    python export_results.py <results_folder> <output_folder> [--no-solar]

<results_folder> is the folder the simulations write to (on Colab: /content/drive/MyDrive/bus_mimo_final).
Writes per_site_results.csv (one row per site and setting) and outage_tables.npz (the controller's outage tables).
"""
import sys, os, re, csv
import numpy as np

src = sys.argv[1] if len(sys.argv) > 1 else "bus_mimo_final"
dst = sys.argv[2] if len(sys.argv) > 2 else "."
skip_solar = "--no-solar" in sys.argv
os.makedirs(dst, exist_ok=True)

MISMATCH = ["Matched (true table)", "NLOS K-factor 3 dB (true: none)", "NLOS K-factor 6 dB (true: none)",
            "Angular spread 5 deg (true 10)", "Angular spread 20 deg (true 10)",
            "Table built at 20 km/h (true 40)", "Table built at 80 km/h (true 40)",
            "Path-loss bias -6 dB", "Path-loss bias -3 dB", "Path-loss bias +3 dB", "Path-loss bias +6 dB"]
ROB = {"base": "GPS-distance baseline comparison"}

def rob_setting(tag):
    if tag.startswith("pl"):  return f"path-loss measurement error {tag[2:]} dB"
    if tag.startswith("eta"): return f"arrival-estimate error {tag[3:]} s"
    if tag.startswith("pw"):
        pf, pc = tag[2:].split("_"); return f"fixed power {pf} W, chain power {pc} W"
    return ROB.get(tag, tag)

rows = []
for f in sorted(os.listdir(src)):
    if not f.endswith(".npy"):
        continue
    a = np.load(os.path.join(src, f))
    m = re.fullmatch(r"res_v(\d+)_b(\d+)_(.+)_site(\d+)\.npy", f)
    if m:
        rows.append(("main", f"speed {m[1]} km/h, battery {m[2]} Wh", m[3], int(m[4]), a)); continue
    m = re.fullmatch(r"rob_(base|pl\d+|eta\d+|pw\d+_\d+)_(.+)_site(\d+)\.npy", f)
    if m:
        rows.append(("robustness", rob_setting(m[1]), m[2], int(m[3]), a)); continue
    m = re.fullmatch(r"mm_s(\d+)_site(\d+)\.npy", f)
    if m:
        rows.append(("table_mismatch", MISMATCH[int(m[1])], "Proposed_Kalman", int(m[2]), a)); continue
    m = re.fullmatch(r"sol_b(\d+)_(.+)_site(\d+)\.npy", f)
    if m and not skip_solar:
        rows.append(("real_solar", f"battery {m[1]} Wh", m[2], int(m[3]), a))

with open(os.path.join(dst, "per_site_results.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["experiment", "setting", "policy", "site", "energy_kWh_per_day", "outage_percent",
                "no_power_hours_per_day", "mean_active_antennas", "antenna_switches_per_day"])
    for e, s, p, n, a in rows:
        w.writerow([e, s, p, n] + [round(float(x), 4) for x in a])

tabs = {}
for f in sorted(os.listdir(src)):
    m = re.fullmatch(r"(tab_v\d+|tabmm_[A-Za-z0-9]+)_(\d)_(\d)_(\d)\.npy", f)
    if m:
        key, los, K, i = m[1], int(m[2]), int(m[3]), int(m[4])
        tabs.setdefault(key, np.zeros((2, 2, 3, 7, 4)))[:, los, K-1, i, :] = np.load(os.path.join(src, f))
np.savez_compressed(os.path.join(dst, "outage_tables.npz"), **tabs)
print(f"{len(rows)} result rows and {len(tabs)} outage tables written to {dst}")
print("outage table axes: [csi (0 outdated, 1 Kalman), LOS state (0 NLOS, 1 LOS), buses-1, path-loss bin (90,100,108,114,120,126,132 dB), array size (8,16,32,64)]")
