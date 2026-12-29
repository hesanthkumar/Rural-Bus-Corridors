# Final run. Self-contained: paste into one Colab cell. Safe to stop and re-run;
# finished parts are loaded from the results folder instead of being recomputed.
import os, time
import numpy as np
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import j0
from scipy.linalg import toeplitz

# ---------- radio assumptions ----------
fc, B = 3.5e9, 20e6
P_ue, P_bs = 0.2, 10.0
noise_ul = 10**((-174+10*np.log10(B)+7-30)/10)
noise_dl = 10**((-174+10*np.log10(B)+9-30)/10)
pl0 = 20*np.log10(4*np.pi*fc/3e8)
K_rice, spread = 10**0.6, np.radians(10)
Ts, N_obs, steps, order = 0.5e-3, 20, 2, 4
speed_kmh, gamma, eps = 40, 10.0, 0.05     # 10 dB target, 5% outage limit
MS = [8, 16, 32, 64]
KMAX = 3
road_off, half = 100.0, 500.0              # road offset and coverage (m)
d_bins = np.array([120, 200, 280, 360, 440, 510])

def steer(th, M):
    return np.exp(1j*np.pi*np.outer(np.arange(M), np.sin(th)))

def channel(rg, M, d, th, trials):
    cn = lambda *s: (rg.standard_normal(s)+1j*rg.standard_normal(s))/np.sqrt(2)
    beta = 10**(-(pl0+30*np.log10(d))/10)
    a = steer([th], M)
    A = steer(th+spread*rg.standard_normal(200), M)
    R = beta*(K_rice*(a@a.conj().T)+A@A.conj().T/200)/(K_rice+1)
    lam, V = np.linalg.eigh(R)
    lam = np.clip(lam, 1e-6*lam.max(), None)
    s2 = noise_ul/(KMAX*P_ue)
    fD = speed_kmh/3.6*fc/3e8
    w, U = np.linalg.eigh(toeplitz(j0(2*np.pi*fD*Ts*np.arange(N_obs+steps))))
    g = np.einsum('tn,nmi->tmi', U*np.sqrt(np.clip(w, 0, None)),
                  cn(N_obs+steps, M, trials))
    y = g[:N_obs]+np.sqrt(s2/lam)[None, :, None]*cn(N_obs, M, trials)
    r = j0(2*np.pi*fD*Ts*np.arange(order+1))
    C0 = toeplitz(r[:order])+1e-3*np.eye(order)
    c = np.linalg.solve(C0, r[1:])
    q = max(1-c@r[1:], 1e-4)
    F = np.eye(order, k=-1); F[0] = c
    x = np.zeros((M, order, trials), complex); P = np.tile(C0, (M, 1, 1))
    for t in range(N_obs):
        if t > 0:
            x = F@x; P = F@P@F.T; P[:, 0, 0] += q
        G = P[:, :, 0]/(P[:, 0, 0]+s2/lam)[:, None]
        x = x+G[:, :, None]*(y[t]-x[:, 0, :])[:, None, :]
        P = P-G[:, :, None]*P[:, 0, :][:, None, :]
    for _ in range(steps):
        x = F@x
    sc = np.sqrt(lam)[:, None]
    return (V@(sc*g[-1]),
            V@(sc*(y[N_obs-1]/(1+s2/lam)[:, None])),
            V@(sc*x[:, 0, :]))

def build_table(geoms=12, trials=150):
    """tab[csi][K-1, distance bin, M index] = outage probability (ZF)."""
    tab = np.zeros((2, KMAX, len(d_bins), len(MS)))
    for K in range(1, KMAX+1):
        for i, d in enumerate(d_bins):
            for j, M in enumerate(MS):
                for n in range(geoms):
                    rg = np.random.default_rng(1000*K+100*i+n)
                    ds = [d]+list(rg.choice(d_bins, K-1))
                    ths = np.arcsin(rg.uniform(-0.9, 0.9, K))
                    ch = [channel(rg, M, ds[k], ths[k], trials) for k in range(K)]
                    H, old, pred = [np.stack([c[m] for c in ch]).transpose(2, 0, 1)
                                    for m in range(3)]
                    for s, E in enumerate([old, pred]):
                        EH = E.conj().transpose(0, 2, 1)
                        W = EH@np.linalg.inv(E@EH)
                        W /= np.linalg.norm(W, axis=1, keepdims=True)
                        A = (P_bs/K)*np.abs(H@W)**2
                        sig = A[:, 0, 0]
                        sinr = sig/(A[:, 0].sum(axis=1)-sig+noise_dl)
                        tab[s, K-1, i, j] += np.mean(sinr < gamma)/geoms
    return tab

# ---------- traffic, power and solar assumptions ----------
P_fix, P_chain, P_sleep, P_bb = 100.0, 3.0, 20.0, 10.0   # W
P_pa = P_bs/0.35
E_switch = 1.0                    # J per antenna chain switched
WAKE = 30                         # wake-up delay (s)
delay_std, eta_std, gps_std = 180.0, 45.0, 10.0          # s, s, m
PV_peak, BATT = 600.0, 3000.0     # W, Wh
T = 86400
v = speed_kmh/3.6
dur = int(2*half/v)

def make_day(rg):
    sched = np.concatenate([np.arange(6*3600, 22*3600, 1200),
                            np.arange(6*3600+600, 22*3600, 1200)])
    start = (sched+delay_std*rg.standard_normal(len(sched))).astype(int)
    dist = [[] for _ in range(T)]
    for s in start:
        for u in range(dur):
            if 0 <= s+u < T:
                dist[s+u].append(np.hypot(-half+v*u, road_off))
    return sched, start, dist, rg.uniform(0.3, 1.0)   # last value: cloud factor

def window(centres, before, after):
    on = np.zeros(T, bool)
    for c in centres:
        on[max(int(c-before), 0):min(int(c+after), T)] = True
    return on

def bin_of(d):
    return min(np.searchsorted(d_bins, d), len(d_bins)-1)

def run_day(policy, tab, day, rg, soc):
    sched, start, dist, cloud = day
    eta = start+eta_std*rg.standard_normal(len(start))
    present = np.array([len(x) > 0 for x in dist])
    if policy == "Always-on":
        cmd = np.ones(T, bool)
    elif policy == "Reactive":
        cmd = present
    elif policy == "Timetable":
        cmd = window(sched, 2*delay_std+WAKE, dur+2*delay_std)
    elif policy == "Oracle":
        cmd = window(start, WAKE, dur)
    else:
        cmd = window(eta, 2*eta_std+WAKE, dur+2*eta_std)
    adaptive = policy in ("GPS+adaptive (outdated)", "Proposed (Kalman)", "Oracle")
    csi = 0 if policy in ("Always-on", "Reactive", "Timetable",
                          "GPS-only (fixed 64)", "GPS+adaptive (outdated)") else 1
    awake_for, energy, out, total, short, switches = 0, 0.0, 0.0, 0, 0, 0
    used, prev = [], 0
    for t in range(T):
        awake_for = awake_for+1 if cmd[t] else 0
        ready = awake_for > WAKE or policy == "Always-on"
        M = 0
        if ready:
            M = 64
            if adaptive:
                M = MS[0]
                if dist[t]:
                    K = min(len(dist[t]), KMAX)
                    far = bin_of(max(dist[t])+gps_std*rg.standard_normal())
                    ok = np.where(tab[csi, K-1, far] <= eps)[0]
                    M = MS[ok[0]] if len(ok) else MS[-1]
        if cmd[t] and not ready:
            p = P_fix                             # waking up
        elif ready:
            p = P_fix+M*P_chain+(P_pa+P_bb if dist[t] else 0)
        else:
            p = P_sleep
        p += E_switch*abs(M-prev)                 # J over a 1 s step
        switches += M != prev
        prev = M
        hr = t/3600
        pv = (PV_DAY[t] if PV_DAY is not None else (PV_peak*cloud*max(np.sin(np.pi*(hr-6)/12), 0) if 6 < hr < 18 else 0))
        soc += (pv-p)/3600
        dead = soc < 0
        soc = min(max(soc, 0), BATT)
        short += dead
        energy += p/3600000
        K = min(len(dist[t]), KMAX)
        for d in dist[t]:
            total += 1
            if M == 0 or dead:
                out += 1
            else:
                out += tab[csi, K-1, bin_of(d), MS.index(M)]
        if dist[t] and M:
            used.append(M)
    return [energy, 100*out/total, short/3600, np.mean(used), switches], soc

h_bs, h_ut, h_bld, W_st = 30.0, 3.5, 5.0, 20.0
x = np.arange(-half, half+1, 5.0)
d2 = np.hypot(x, road_off); d3 = np.hypot(d2, h_bs-h_ut); fg = fc/1e9
PL_los = (20*np.log10(40*np.pi*d3*fg/3) + min(0.03*h_bld**1.72, 10)*np.log10(d3)
          - min(0.044*h_bld**1.72, 14.77) + 0.002*np.log10(h_bld)*d3)
PL_nl = np.maximum(PL_los,
    161.04-7.1*np.log10(W_st)+7.5*np.log10(h_bld)
    - (24.37-3.7*(h_bld/h_bs)**2)*np.log10(h_bs)
    + (43.42-3.1*np.log10(h_bs))*(np.log10(d3)-3) + 20*np.log10(fg)
    - (3.2*np.log10(11.75*h_ut)**2-4.97))

def make_site(seed):
    """One roadside site: the same obstacles for every bus and every day."""
    rg = np.random.default_rng(10000+seed)
    def field(dc):
        C = np.exp(-np.abs(x[:, None]-x[None, :])/dc)
        return np.linalg.cholesky(C+1e-9*np.eye(len(x)))@rg.standard_normal(len(x))
    p_los = np.exp(-(d2-10)/1000)
    ref = np.sort(np.random.default_rng(0).standard_normal(10**6))
    los = field(60) < ref[(p_los*(len(ref)-1)).astype(int)]
    pl = np.where(los, PL_los+4*field(37), PL_nl+8*field(120))
    return pl, los

pl_bins = np.array([90, 100, 108, 114, 120, 126, 132])
def pbin(p):
    return min(np.searchsorted(pl_bins, p), len(pl_bins)-1)

def table_cell(los, K, i, geoms=16, trials=150):
    """Outage for one state: [csi, antenna option]."""
    global K_rice
    K_rice = 10**0.7 if los else 0.0
    cell = np.zeros((2, len(MS)))
    d_eq = 10**((pl_bins[i]-pl0)/30)
    for j, M in enumerate(MS):
        for n in range(geoms):
            rg = np.random.default_rng(1000*K+100*i+n)
            th = np.arcsin(rg.uniform(-0.9, 0.9, K))
            ch = [channel(rg, M, d_eq, th[k], trials) for k in range(K)]
            H, old, pred = [np.stack([c[m] for c in ch]).transpose(2, 0, 1)
                            for m in range(3)]
            for s, E in enumerate([old, pred]):
                EH = E.conj().transpose(0, 2, 1)
                Wm = EH@np.linalg.inv(E@EH)
                Wm /= np.linalg.norm(Wm, axis=1, keepdims=True)
                A = (P_bs/K)*np.abs(H@Wm)**2
                sig = A[:, 0, 0]
                sinr = sig/(A[:, 0].sum(1)-sig+noise_dl)
                cell[s, j] += np.mean(sinr < gamma)/geoms
    return cell

HOLD = 5

def buses_by_time(start):
    """Positions (index into x) of all buses at each second."""
    at = [[] for _ in range(T)]
    for n, s in enumerate(start):
        forward = n < len(start)//2
        for u in range(dur):
            if 0 <= s+u < T:
                px = -half+v*u if forward else half-v*u
                at[s+u].append(int(round((px+half)/5)))
    return at

def run_day2(policy, tab, site, seed, soc):
    pl, los = site
    sched, start, _, cloud = make_day(np.random.default_rng(seed))
    rg = np.random.default_rng(500+seed)
    at = buses_by_time(start)
    eta = start+eta_std*rg.standard_normal(len(start))
    if policy == "Reactive":
        cmd = np.array([len(a) > 0 for a in at])
    elif policy == "Oracle":
        cmd = window(start, WAKE, dur)
    else:
        cmd = window(eta, 2*eta_std+WAKE, dur+2*eta_std)
    adaptive = policy in ("Adaptive (outdated)", "Proposed (Kalman)", "Oracle")
    csi = 0 if policy in ("Reactive", "Adaptive (outdated)") else 1   # fair: fixed arrays get Kalman too
    fixed = int(policy.split()[-1]) if policy.startswith("Fixed") else 64
    awake = prev = switches = short = total = 0
    last_up, energy, out, used = -10**9, 0.0, 0.0, []
    for t in range(T):
        awake = awake+1 if cmd[t] else 0
        ready = awake > WAKE
        M = 0
        if ready:
            M = fixed
            if adaptive:
                M = MS[0]
                if at[t]:
                    K = min(len(at[t]), KMAX)
                    worst = max(pl[i] for i in at[t])+2*rg.standard_normal()  # pilot error
                    ok = np.where(tab[csi, 0, K-1, pbin(worst)] <= eps)[0]    # assume NLOS
                    M = MS[ok[0]] if len(ok) else MS[-1]
                if M >= prev:
                    last_up = t
                elif t-last_up < HOLD:
                    M = prev
        if cmd[t] and not ready:
            p = P_fix
        elif ready:
            p = P_fix+M*P_chain+(P_pa+P_bb if at[t] else 0)
        else:
            p = P_sleep
        p += E_switch*abs(M-prev)
        switches += M != prev
        prev = M
        hr = t/3600
        pv = (PV_DAY[t] if PV_DAY is not None else (PV_peak*cloud*max(np.sin(np.pi*(hr-6)/12), 0) if 6 < hr < 18 else 0))
        soc += (pv-p)/3600
        dead = soc < 0
        soc = min(max(soc, 0), BATT)
        short += dead
        energy += p/3.6e6
        K = min(len(at[t]), KMAX)
        for i in at[t]:
            total += 1
            out += 1 if (M == 0 or dead) else tab[csi, int(los[i]), K-1,
                                                  pbin(pl[i]), MS.index(M)]
        if at[t] and M:
            used.append(M)
    return [energy, 100*out/total, short/3600, np.mean(used), switches], soc



# ---------- real solar data experiment (PVGIS) ----------
import os, time, datetime
from scipy import stats
PVFILE = next((p for p in ["/content/solar.csv", "/content/pvgis.csv", "/content/drive/MyDrive/bus_mimo_final/solar.csv", "solar.csv", "pvgis.csv"] if os.path.exists(p)), None)
if PVFILE is None:
    raise SystemExit("Solar file not found: run the download cell above first (it saves /content/solar.csv)")
OUT = ("/content/drive/MyDrive/bus_mimo_final" if os.path.isdir("/content/drive/MyDrive") else "bus_mimo_final")
os.makedirs(OUT, exist_ok=True)
T0, LIMIT = time.time(), float(os.environ.get("TIME_LIMIT", "inf"))
SITES = int(os.environ.get("SOLAR_SITES", "30")); DAYS = 3
UTC_OFFSET_H = 5.5                      # India Standard Time; change for another time zone
PV_DAY = None

def cached(name, fn):
    path = f"{OUT}/{name}.npy"
    if os.path.exists(path):
        return np.load(path)
    if time.time()-T0 > LIMIT:
        raise SystemExit("time limit reached; run again to continue")
    val = np.asarray(fn()); np.save(path, val); return val

# --- read the solar file: either NASA POWER (YEAR,MO,DY,HR,ALLSKY_SFC_SW_DWN,...) or PVGIS (time,P,...). Time is UTC. ---
PANEL_W, PERF_RATIO = 600.0, 0.80        # 0.6 kWp panel, 80% performance ratio (assumed) when only irradiance is given
lines = open(PVFILE).read().splitlines()
tt, pp = [], []
nasa_hi = next((i for i, l in enumerate(lines) if l.startswith("YEAR,")), None)
if nasa_hi is not None:
    cols = lines[nasa_hi].split(",")
    ig = cols.index("ALLSKY_SFC_SW_DWN")
    missing = 0
    for l in lines[nasa_hi+1:]:
        if not l or not (l[0].isdigit()):
            continue
        p_ = l.split(",")
        g = float(p_[ig])
        if g < 0:
            missing += 1; g = 0.0                 # NASA marks missing values as -999
        tt.append(datetime.datetime(int(p_[0]), int(p_[1]), int(p_[2]), int(float(p_[3]))))
        pp.append(min(g/1000.0*PANEL_W*PERF_RATIO, PANEL_W))
    print(f"NASA POWER irradiance converted to PV power (panel {PANEL_W:.0f} W, performance ratio {PERF_RATIO}); missing values: {missing}")
else:
    hi = next(i for i, l in enumerate(lines) if l.startswith("time,"))
    for l in lines[hi+1:]:
        if not l or not l[0].isdigit():
            break
        parts = l.split(",")
        tt.append(datetime.datetime.strptime(parts[0], "%Y%m%d:%H%M")); pp.append(float(parts[1]))
pp = np.array(pp)
local = [t.replace(minute=0)+datetime.timedelta(minutes=30, hours=UTC_OFFSET_H) for t in tt]   # hour centre, local time
midnight0 = (local[0]+datetime.timedelta(days=1)).replace(hour=0, minute=0)
secs = np.array([(t-midnight0).total_seconds() for t in local])
ND = int((secs[-1]-0)//86400)-1
PV_DAYS = [np.interp(np.arange(86400)+d*86400, secs, pp) for d in range(ND)]
print(f"Solar file: {len(pp)} hourly values, peak {pp.max():.0f} W, {ND} usable days, "
      f"mean daily energy {pp.sum()/ (len(pp)/24)/1000:.2f} kWh")

speed_kmh, v = 40, 40/3.6
dur = int(2*half/v)
tab = np.zeros((2, 2, KMAX, len(pl_bins), len(MS)))
for los in [0, 1]:
    for K in range(1, KMAX+1):
        for i in range(len(pl_bins)):
            tab[:, los, K-1, i] = cached(f"tab_v40_{los}_{K}_{i}", lambda: table_cell(los, K, i))

def site_run(policy, n, batt):
    def one():
        global PV_DAY, BATT
        BATT = batt
        d0 = (n*12) % (ND-DAYS)          # sites spread over the whole year
        soc, rows = BATT/2, []
        for day in range(DAYS):
            PV_DAY = PV_DAYS[d0+day]
            row, soc = run_day2(policy, tab, make_site(n), day, soc)
            rows.append(row)
        PV_DAY = None
        return np.mean(rows, axis=0)
    return cached(f"sol_b{batt}_{policy.replace(' ', '_').replace('(', '').replace(')', '')}_site{n}", one)

def ci(x):
    return stats.t.ppf(0.975, len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))

POLS = ["Fixed 8", "Fixed 16", "Fixed 32", "Fixed 64", "Proposed (Kalman)"]
month = np.array([min(11, (((n*12) % (ND-DAYS))*12)//ND) for n in range(SITES)])
res = {}
for batt in [3000, 1000]:
    print(f"\n=== Real solar data, battery {batt} Wh, 40 km/h, {SITES} sites (start days spread over the year) ===")
    print(f"{'Policy':22s}{'kWh/day':>9s}{'Outage %':>16s}{'Worst':>8s}{'Short h/day':>13s}")
    for p in POLS:
        a = np.array([site_run(p, n, batt) for n in range(SITES)])
        res[batt, p] = a
        print(f"{p:22s}{a[:,0].mean():9.2f}{a[:,1].mean():9.2f} +/-{ci(a[:,1]):5.2f}{a[:,1].max():8.2f}{a[:,2].mean():13.2f}", flush=True)

print("\n=== Outage (%) by season of the test days, battery 1000 Wh ===")
names = ["Jan-Feb", "Mar-Apr", "May-Jun", "Jul-Aug", "Sep-Oct", "Nov-Dec"]
print(f"{'Period':10s}{'sites':>6s}{'Proposed':>10s}{'Fixed 64':>10s}{'Prop. short h':>15s}{'F64 short h':>13s}")
for k, nm in enumerate(names):
    idx = np.where(month//2 == k)[0]
    if len(idx) == 0:
        continue
    a, b = res[1000, "Proposed (Kalman)"][idx], res[1000, "Fixed 64"][idx]
    print(f"{nm:10s}{len(idx):6d}{a[:,1].mean():10.2f}{b[:,1].mean():10.2f}{a[:,2].mean():15.2f}{b[:,2].mean():13.2f}")
print("\nFINISHED")
