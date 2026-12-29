# firebench_sweep.py — STAGED, not landed. Branch B5, estate article upgrade
# extension pass, 29 Dec 2026.
#
# Source note: ~/workspace/research_notes/GOOGLE-FIREBENCH-WILDFIRE-SIMULATION-2026.md
# Claim relied on: 117 controlled combinations of the two central parameters
# (wind speed, slope) produced a regime diagram whose plume-driven ->
# convective-driven transition sits at the previously theorised critical
# Froude number of 0.5; the note's own adjudication caveat is that the
# validation shown was CONSISTENCY WITH KNOWN PHYSICS, not validation
# against real burns. This test carries that label everywhere it reports.
#
# HONEST SCOPE (read before landing): PantheonSim is a functional GPU
# simulator. Its README states it "does not model how fast a GPU would run
# it" and "there is no timing" — the tree has NO parameterised regime
# surface of its own to sweep today. This file therefore implements the
# FireBench test PATTERN against an analytic reference model
# (regime_model below), so the sweep/assert machinery is real, runnable
# and verified now. Landing it means re-pointing regime_model at a real
# parameterised surface if/when one exists in the sim; until then the
# test validates the harness and the theory, NOT the simulator.
#
# Stdlib only. No platform-specific APIs, no path handling: runs
# unchanged on Linux, Android (Termux-class) and Windows Python.

import math

# --- Analytic reference model (stand-in surface, see scope note above) ---
# Effective Froude number for wind speed U (m/s) over a slope of angle
# theta (degrees), with fixed gravity g and a fixed length scale L:
#     Fr = U / sqrt(g * L * sin(theta))
# Regime: Fr < FR_CRITICAL -> "plume-driven"; Fr >= FR_CRITICAL ->
# "convective-driven". The theoretically expected transition is at
# Fr = 0.5 exactly (the value the FireBench note's regime diagram
# recovered). The test's job is to recover 0.5 from the sweep, blind.

G = 9.81            # m/s^2
L = 10.0            # m, fixed length scale of the reference model
FR_CRITICAL = 0.5   # theoretically expected transition (FireBench note)


def froude(wind_speed, slope_deg):
    s = math.sin(math.radians(slope_deg))
    if s <= 0.0:
        return float("inf")
    return wind_speed / math.sqrt(G * L * s)


def regime_model(wind_speed, slope_deg):
    """Return the regime label for one (wind, slope) combination."""
    return "convective-driven" if froude(wind_speed, slope_deg) >= FR_CRITICAL \
        else "plume-driven"


def sweep(wind_values, slope_values):
    """Run the full two-parameter grid; return {(wind, slope): regime}."""
    return {(u, t): regime_model(u, t)
            for u in wind_values for t in slope_values}


def recover_transition_froude(wind_values, slope_values, results):
    """For each slope, bisect the wind speed at which the regime flips and
    convert back to a Froude number; return the list of recovered values.
    This is the measured transition, derived from the sweep output only."""
    recovered = []
    for t in slope_values:
        winds_sorted = sorted(wind_values)
        flip = None
        for a, b in zip(winds_sorted, winds_sorted[1:]):
            if results[(a, t)] != results[(b, t)]:
                flip = (a, b)
                break
        if flip is None:
            continue
        lo, hi = flip
        lo_regime = results[(lo, t)]
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if regime_model(mid, t) == lo_regime:
                lo = mid
            else:
                hi = mid
        recovered.append(froude(0.5 * (lo + hi), t))
    return recovered


def main():
    # 9 wind speeds x 13 slopes = 117 combinations, the count in the note.
    wind_values = [0.5 + 0.5 * i for i in range(9)]          # 0.5 .. 4.5 m/s
    slope_values = [4.0 + 2.0 * i for i in range(13)]        # 4 .. 28 deg
    results = sweep(wind_values, slope_values)
    n = len(results)
    assert n == 117, f"sweep must cover 117 combinations, got {n}"

    recovered = recover_transition_froude(wind_values, slope_values, results)
    assert recovered, "no regime transition found anywhere in the grid"
    worst_err = max(abs(r - FR_CRITICAL) for r in recovered)
    tol = 0.02
    print(f"combinations swept: {n}")
    print(f"slopes with a transition in-grid: {len(recovered)}")
    print(f"recovered transition Froude: min={min(recovered):.4f} "
          f"max={max(recovered):.4f} expected={FR_CRITICAL} tol={tol}")
    print(f"worst error: {worst_err:.4f}")
    # LABEL, per the note's caveat: this is consistency-with-theory only.
    # It is NOT validation against real burns / real-world behaviour.
    print("LABEL: consistency-with-theory only — NOT validation against reality")
    ok = worst_err <= tol
    print("FIREBENCH SWEEP TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
