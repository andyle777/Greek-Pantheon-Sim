# validation_moments.py — STAGED, not landed. Branch B5, estate article
# upgrade extension pass, 29 Dec 2026.
#
# Source note: ~/workspace/research_notes/GOOGLE-HEISENBERG-SPIN-CHAIN-KPZ-2026.md
# Claims relied on: (1) mean and variance matched KPZ while skewness and
# kurtosis did not — universality claims live or die in the higher
# moments; (2) the XXZ control sweep reproducing all three known
# transport regimes (diffusive Delta>1, ballistic Delta<1, superdiffusive
# Delta=1) is what licensed believing the deviation at the contested
# point.
#
# What this adds to PantheonSim validation reporting:
#   (a) distribution_report() — mean, variance, SKEWNESS and KURTOSIS
#       reported together; a scaling/universality-style claim may not be
#       filed on mean/variance alone.
#   (b) control_sweep_gate() — a contested-point result is REPORTABLE
#       only if every control in the sweep reproduced its known regime
#       at its expected parameter value. The gate returns the verdict;
#       callers must not print a contested result when it is False.
#
# The self-test below exercises both requirements on synthetic cases
# with known ground truth (the same manufactured-ground-truth pattern
# as the note's control sweep). Wiring the report into a specific
# PantheonSim validation case happens at landing, at Andy's tap.
#
# Stdlib only. No platform-specific APIs: runs unchanged on Linux,
# Android and Windows Python.

import math
import random


def distribution_report(samples):
    """Mean, variance, skewness, excess kurtosis of a sample set."""
    n = len(samples)
    if n < 4:
        raise ValueError("need at least 4 samples for stable higher moments")
    mean = sum(samples) / n
    m2 = sum((x - mean) ** 2 for x in samples) / n
    if m2 == 0.0:
        raise ValueError("zero-variance samples: higher moments undefined")
    m3 = sum((x - mean) ** 3 for x in samples) / n
    m4 = sum((x - mean) ** 4 for x in samples) / n
    return {
        "n": n,
        "mean": mean,
        "variance": m2,
        "skewness": m3 / m2 ** 1.5,
        "kurtosis_excess": m4 / m2 ** 2 - 3.0,
    }


def classify_transport(msd_exponent):
    """XXZ-style regime from a mean-squared-displacement scaling exponent:
    ~1 diffusive, ~2 ballistic, ~1.5 superdiffusive (KPZ class)."""
    if abs(msd_exponent - 2.0) < 0.25:
        return "ballistic"
    if abs(msd_exponent - 1.5) < 0.25:
        return "superdiffusive"
    if abs(msd_exponent - 1.0) < 0.25:
        return "diffusive"
    return "unclassified"


def control_sweep_gate(controls):
    """controls: list of (name, measured_regime, expected_regime).
    Returns (reportable, failures). A contested result may be reported
    only when reportable is True."""
    failures = [(name, meas, exp) for name, meas, exp in controls
                if meas != exp]
    return (not failures), failures


def _synthetic_msd(exponent, steps=40, seed=7):
    """Manufactured ground truth: MSD(t) ~ t**exponent with mild noise;
    the fitted exponent is recovered by log-log least squares."""
    rng = random.Random(seed)
    xs, ys = [], []
    for t in range(1, steps + 1):
        msd = (t ** exponent) * (1.0 + rng.uniform(-0.03, 0.03))
        xs.append(math.log(t))
        ys.append(math.log(msd))
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den


def main():
    failures = []

    # (a) Higher moments separate what mean/variance cannot.
    # Two samples sets engineered to share mean ~0 and variance ~1 but
    # with different skewness: a symmetric set and a right-skewed set.
    rng = random.Random(11)
    symmetric = [rng.gauss(0.0, 1.0) for _ in range(4000)]
    skewed_raw = [rng.expovariate(1.0) for _ in range(50000)]
    m = sum(skewed_raw) / len(skewed_raw)
    sd = math.sqrt(sum((x - m) ** 2 for x in skewed_raw) / len(skewed_raw))
    skewed = [(x - m) / sd for x in skewed_raw]  # standardised: mean 0, var 1
    rs = distribution_report(symmetric)
    rk = distribution_report(skewed)
    print(f"symmetric: mean={rs['mean']:+.3f} var={rs['variance']:.3f} "
          f"skew={rs['skewness']:+.3f} kurt_excess={rs['kurtosis_excess']:+.3f}")
    print(f"skewed   : mean={rk['mean']:+.3f} var={rk['variance']:.3f} "
          f"skew={rk['skewness']:+.3f} kurt_excess={rk['kurtosis_excess']:+.3f}")
    if abs(rs["mean"] - rk["mean"]) > 0.1 or abs(rs["variance"] - rk["variance"]) > 0.1:
        failures.append("control sets failed to share mean/variance")
    if abs(rs["skewness"]) > 0.2:
        failures.append(f"symmetric set skewness off: {rs['skewness']:.3f}")
    # Exponential ground truth: skewness 2, excess kurtosis 6.
    if abs(rk["skewness"] - 2.0) > 0.35:
        failures.append(f"skewed set skewness off: {rk['skewness']:.3f} (expect ~2)")
    if abs(rk["kurtosis_excess"] - 6.0) > 2.0:
        failures.append(f"skewed set kurtosis off: {rk['kurtosis_excess']:.3f} (expect ~6)")

    # (b) Control sweep must reproduce all three known regimes before a
    # contested point is reportable. XXZ mapping: Delta>1 diffusive,
    # Delta<1 ballistic, Delta=1 superdiffusive (the contested class).
    controls = []
    for name, delta, exponent, expected in (
        ("Delta=0.5", 0.5, 2.0, "ballistic"),
        ("Delta=1.0", 1.0, 1.5, "superdiffusive"),
        ("Delta=1.5", 1.5, 1.0, "diffusive"),
    ):
        measured = classify_transport(_synthetic_msd(exponent, seed=int(delta * 10)))
        controls.append((name, measured, expected))
        print(f"control {name}: measured={measured} expected={expected}")
    reportable, gate_failures = control_sweep_gate(controls)
    if not reportable:
        failures.append(f"control sweep gate failed: {gate_failures}")

    # Negative control: corrupt one control and confirm the gate closes.
    bad = [(n, ("diffusive" if e != "diffusive" else "ballistic"), e)
           for n, _, e in controls]
    bad_reportable, _ = control_sweep_gate(bad)
    if bad_reportable:
        failures.append("gate stayed open on a corrupted control sweep")
    else:
        print("negative control: gate correctly closed on corrupted sweep")

    print(f"contested point reportable: {reportable}")
    for f in failures:
        print("  FAIL:", f)
    print("VALIDATION MOMENTS TEST:", "PASS" if not failures else "FAIL")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
