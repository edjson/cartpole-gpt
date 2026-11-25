"""Compare the MATLAB plant (out/ml_<case>_<mode>.csv) with the Python plant
(out/py_<case>.csv float32 as the old sim runs it, out/py64_<case>.csv the
same code in float64) and write out/parity_report.csv plus plots.

    python parity/compare.py --mode A          Tier A: pass/fail, free-swing period, energy drift
    python parity/compare.py --mode B_damping  Tier B: measurement against the Tier A Python run

Angle errors are wrapped: dtheta = atan2(sin(t1 - t2), cos(t1 - t2)).
Rows of the same mode in parity_report.csv are replaced, others kept.
"""

import argparse
import csv
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
CASES = ("free_swing", "step", "replay")
DT = 0.025
M, G = 0.57, 9.81
PEND = {"medium": (0.127, 0.1778, 1.20e-3), "long": (0.230, 0.3302, 7.88e-3)}   # m, l (pivot->CoG), Ip about CoG
TOL = 1e-6
FIELDS = ["mode", "case", "python", "steps", "max_dx", "max_dxdot", "max_dtheta", "max_dthetadot",
          "max_dx_2s", "max_dtheta_2s", "t_dtheta_gt_1e-3", "verdict", "T_python", "T_matlab", "T_rod",
          "T_quanser_Ip", "T_point_mass", "T_err_python_pct", "T_err_matlab_pct", "E_drift_python", "E_drift_matlab",
          "first_trip_t", "trip_reason", "rail_contacts"]


def load(path):
    with open(path) as f:
        r = csv.reader(f)
        head = next(r)
        data = np.array([[float(v) for v in row] for row in r])
    return {h: data[:, i] for i, h in enumerate(head)}


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def period_analytic(m, l, ip, cart=M, g=G):
    """Small-angle period about hanging, cart free, no friction."""
    w2 = m * g * l * (cart + m) / ((cart + m) * (ip + m * l * l) - (m * l) ** 2)
    return 2 * math.pi / math.sqrt(w2)


def period_measured(t, theta):
    """Mean interval between upward zero crossings of (theta - pi), linearly interpolated."""
    y = wrap(theta - math.pi)
    idx = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
    tc = t[idx] - y[idx] * (t[idx + 1] - t[idx]) / (y[idx + 1] - y[idx])
    return float(np.mean(np.diff(tc))) if len(tc) > 2 else float("nan")


def energy(tr, m, l, ip, cart=M, g=G):
    """theta = 0 upright; ip about the CoG."""
    xd, th, thd = tr["x_dot"], tr["theta"], tr["theta_dot"]
    return (0.5 * (cart + m) * xd ** 2 + m * l * np.cos(th) * xd * thd
            + 0.5 * (ip + m * l * l) * thd ** 2 + m * g * l * np.cos(th))


def diffs(a, b):
    return {"x": np.abs(a["x"] - b["x"]), "x_dot": np.abs(a["x_dot"] - b["x_dot"]),
            "theta": np.abs(wrap(a["theta"] - b["theta"])), "theta_dot": np.abs(a["theta_dot"] - b["theta_dot"])}


def plot(case, mode, py, ml, d, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    ax[0].plot(py["t"], py["theta"], label="Python (float64)", lw=2)
    ax[0].plot(ml["t"], ml["theta"], "--", label=f"MATLAB {mode}", lw=1.2)
    ax[0].set_ylabel("theta (rad, 0 = up)")
    ax[0].legend(loc="best")
    ax[1].plot(py["t"], py["x"], lw=2)
    ax[1].plot(ml["t"], ml["x"], "--", lw=1.2)
    ax[1].set_ylabel("x (m)")
    tiny = 1e-18
    ax[2].semilogy(py["t"], d["theta"] + tiny, label="|dtheta| (rad)")
    ax[2].semilogy(py["t"], d["x"] + tiny, label="|dx| (m)")
    ax[2].axhline(TOL, color="k", ls=":", lw=1)
    ax[2].set_ylabel("|MATLAB - Python|")
    ax[2].set_xlabel("t (s)")
    ax[2].legend(loc="best")
    fig.suptitle(f"{case}, mode {mode}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="A")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)
    mode = args.mode
    m, l, ip_quanser = PEND["medium"]
    ip_rod = m * l * l / 3.0          # what the 4/3 in both files' equations means
    info = {}
    info_path = os.path.join(OUT, f"ml_{mode}_info.csv")
    if os.path.exists(info_path):
        with open(info_path) as f:
            info = {r["case"]: r for r in csv.DictReader(f)}
    os.makedirs(os.path.join(OUT, "plots"), exist_ok=True)

    rows = []
    for case in CASES:
        ml = load(os.path.join(OUT, f"ml_{case}_{mode}.csv"))
        refs = [("float32", "py"), ("float64", "py64")] if mode == "A" else [("float64", "py64")]
        for label, tag in refs:
            py = load(os.path.join(OUT, f"{tag}_{case}.csv"))
            assert len(py["t"]) == len(ml["t"]) and np.allclose(py["t"], ml["t"]), f"{case}: time grids differ"
            d = diffs(ml, py)
            first2 = py["t"] <= 2.0 + 1e-9
            over = np.where(d["theta"] > 1e-3)[0]
            row = {"mode": mode, "case": case, "python": label, "steps": len(py["t"]) - 1,
                   "max_dx": d["x"].max(), "max_dxdot": d["x_dot"].max(),
                   "max_dtheta": d["theta"].max(), "max_dthetadot": d["theta_dot"].max(),
                   "max_dx_2s": d["x"][first2].max(), "max_dtheta_2s": d["theta"][first2].max(),
                   "t_dtheta_gt_1e-3": float(py["t"][over[0]]) if len(over) else ""}
            if mode == "A":
                err = max(row["max_dx_2s"], row["max_dtheta_2s"]) if case == "replay" else max(row["max_dx"], row["max_dtheta"])
                # SPEC.md: ~1e-4 or more = a modelling difference; below that it is float rounding
                row["verdict"] = "PASS" if err < TOL else "FAIL (float rounding, < 1e-4)" if err < 1e-4 else "FAIL"
            if case == "free_swing":
                tp, tm = period_measured(py["t"], py["theta"]), period_measured(ml["t"], ml["theta"])
                t_rod = period_analytic(m, l, ip_rod)
                row.update(T_python=tp, T_matlab=tm, T_rod=t_rod, T_quanser_Ip=period_analytic(m, l, ip_quanser),
                           T_point_mass=period_analytic(m, l, 0.0),
                           T_err_python_pct=100 * (tp / t_rod - 1), T_err_matlab_pct=100 * (tm / t_rod - 1))
                ep, em = energy(py, m, l, ip_rod), energy(ml, m, l, ip_rod)
                row.update(E_drift_python=float(np.abs(ep - ep[0]).max()), E_drift_matlab=float(np.abs(em - em[0]).max()))
            if case in info:
                row.update(first_trip_t=info[case]["first_trip_t"], trip_reason=info[case]["trip_reason"],
                           rail_contacts=info[case]["rail_contacts"])
            rows.append(row)
            if tag == "py64" and not args.no_plots:
                plot(case, mode, py, ml, d, os.path.join(OUT, "plots", f"{case}_{mode}.png"))

    report = os.path.join(OUT, "parity_report.csv")
    kept = []
    if os.path.exists(report):
        with open(report) as f:
            kept = [r for r in csv.DictReader(f) if r["mode"] != mode]
    with open(report, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in kept + rows:
            w.writerow({k: (f"{v:.3e}" if isinstance(v, float) and not k.startswith("T_") else
                            f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})

    print(f"mode {mode}")
    print(f"{'case':<11}{'python':<9}{'max|dx| m':>12}{'max|dth| rad':>14}{'first 2 s':>12}{'|dth|>1e-3 at':>15}  verdict")
    for r in rows:
        f2 = max(r["max_dx_2s"], r["max_dtheta_2s"])
        t_over = f"{r['t_dtheta_gt_1e-3']:.3f} s" if r["t_dtheta_gt_1e-3"] != "" else "never"
        print(f"{r['case']:<11}{r['python']:<9}{r['max_dx']:>12.3e}{r['max_dtheta']:>14.3e}{f2:>12.3e}{t_over:>15}  "
              f"{r.get('verdict', '-')}")
    for r in rows:
        if r["case"] == "free_swing":
            print(f"free swing ({r['python']} Python): period Python {r['T_python']:.5f} s, MATLAB {r['T_matlab']:.5f} s; "
                  f"analytic rod (Ip = m l^2/3) {r['T_rod']:.5f} s, Quanser Ip {r['T_quanser_Ip']:.5f} s, "
                  f"point mass {r['T_point_mass']:.5f} s; error vs rod: Python {r['T_err_python_pct']:+.3f} %, "
                  f"MATLAB {r['T_err_matlab_pct']:+.3f} %; energy drift Python {r['E_drift_python']:.2e} J, "
                  f"MATLAB {r['E_drift_matlab']:.2e} J")
    for case, r in info.items():
        if r["first_trip_t"] not in ("NaN", "nan", ""):
            print(f"{case}: quanser_plant's supervisor would trip at t = {float(r['first_trip_t']):.3f} s ({r['trip_reason']})")
        if r["rail_contacts"] not in ("0", ""):
            print(f"{case}: {r['rail_contacts']} steps against the rail")
    print(f"-> {os.path.relpath(report, os.path.dirname(HERE))}")


if __name__ == "__main__":
    main()
