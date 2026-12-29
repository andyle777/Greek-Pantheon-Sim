# terahac.py — STAGED, not landed. Branch B5, estate article upgrade
# extension pass, 29 Dec 2026.
#
# Source note: ~/workspace/research_notes/GOOGLE-TERAHAC-CLUSTERING-2026.md
# Claim relied on: relaxing each HAC merge to within a factor (1+eps) of
# the greedy choice gives nearly-linear work; at eps=0.1 the note reports
# experimentally minimal quality loss versus exact HAC (75x+ faster than
# quadratic algorithms), validated against exact HAC on graphs small
# enough to compute it; exact average-linkage HAC is proven
# parallelisation-hard, which licenses the approximation.
#
# GUARANTEE DISCIPLINE (from the note, binding on this code's docs):
# the (1+eps) bound is a PER-STEP guarantee — each individual merge is
# within (1+eps) of that step's greedy distance. It is NOT an end-to-end
# quality proof. End-to-end quality at scale is MEASURED, not proven;
# the validation test below measures it against exact HAC on small
# graphs, which is exactly the validation the note itself performed.
# Nothing in this file may be cited as proving quality at scale.
#
# Use in PantheonSim: workload/dependency graph partitioning — cluster
# graph nodes by average-linkage distance over a caller-supplied
# distance matrix. eps defaults to 0.1, per the note.
#
# Stdlib only. No platform-specific APIs: runs unchanged on Linux,
# Android and Windows Python.

import random
import time

DEFAULT_EPS = 0.1


def _avg_linkage(dist, a_members, b_members):
    total = 0.0
    for i in a_members:
        row = dist[i]
        for j in b_members:
            total += row[j]
    return total / (len(a_members) * len(b_members))


def exact_hac(dist):
    """Exact average-linkage agglomerative clustering.
    Returns the merge list: [(height, frozenset(members)), ...]."""
    n = len(dist)
    clusters = [frozenset([i]) for i in range(n)]
    merges = []
    while len(clusters) > 1:
        best = None
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                d = _avg_linkage(dist, clusters[a], clusters[b])
                if best is None or d < best[0]:
                    best = (d, a, b)
        d, a, b = best
        merged = clusters[a] | clusters[b]
        merges.append((d, merged))
        clusters = [c for k, c in enumerate(clusters) if k not in (a, b)]
        clusters.append(merged)
    return merges


def approx_hac(dist, eps=DEFAULT_EPS):
    """(1+eps)-approximate average-linkage HAC. At each step the greedy
    distance dmin is computed, and ANY merge with distance <= (1+eps)*dmin
    is admissible; this implementation deterministically takes the
    LARGEST admissible distance (worst admissible choice) so the
    validation test measures the approximation under adversarial
    tie-breaking, not a lucky one. Per-step guarantee only — see header."""
    if eps < 0:
        raise ValueError("eps must be >= 0")
    n = len(dist)
    clusters = [frozenset([i]) for i in range(n)]
    merges = []
    while len(clusters) > 1:
        pairs = []
        dmin = None
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                d = _avg_linkage(dist, clusters[a], clusters[b])
                pairs.append((d, a, b))
                if dmin is None or d < dmin:
                    dmin = d
        limit = (1.0 + eps) * dmin
        admissible = [p for p in pairs if p[0] <= limit]
        d, a, b = max(admissible)  # worst admissible, deterministic
        merged = clusters[a] | clusters[b]
        merges.append((d, merged))
        clusters = [c for k, c in enumerate(clusters) if k not in (a, b)]
        clusters.append(merged)
    return merges


def total_merge_cost(merges):
    return sum(h for h, _ in merges)


def _random_dist(n, seed):
    rng = random.Random(seed)
    pts = [(rng.random(), rng.random()) for _ in range(n)]
    return [[((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5
             for (x2, y2) in pts] for (x1, y1) in pts]


def main():
    failures = []
    tol = 0.10  # stated tolerance: approx total merge cost within 10%
                # of exact on these small graphs, worst-admissible picks.
    print(f"eps default: {DEFAULT_EPS}; quality tolerance vs exact: {tol:.0%} "
          f"(measured on small graphs — NOT a proof at scale)")
    worst_rel = 0.0
    for seed in (1, 2, 3, 4, 5):
        dist = _random_dist(12, seed)
        t0 = time.perf_counter()
        exact = exact_hac(dist)
        t_exact = time.perf_counter() - t0
        t0 = time.perf_counter()
        approx = approx_hac(dist, eps=DEFAULT_EPS)
        t_approx = time.perf_counter() - t0
        ce, ca = total_merge_cost(exact), total_merge_cost(approx)
        rel = abs(ca - ce) / ce if ce else 0.0
        worst_rel = max(worst_rel, rel)
        print(f"seed {seed}: exact cost={ce:.4f} approx cost={ca:.4f} "
              f"rel diff={rel:.4f} exact={t_exact * 1e3:.2f}ms "
              f"approx={t_approx * 1e3:.2f}ms")
        if rel > tol:
            failures.append(f"seed {seed}: rel diff {rel:.4f} > tol {tol}")
        if len(exact) != len(approx):
            failures.append(f"seed {seed}: merge count differs")
    # eps=0 must reproduce exact HAC merge heights exactly.
    dist = _random_dist(10, 99)
    if [h for h, _ in approx_hac(dist, eps=0.0)] != [h for h, _ in exact_hac(dist)]:
        failures.append("eps=0 does not reproduce exact HAC")
    else:
        print("eps=0 reproduces exact HAC merge heights: yes")
    print(f"worst relative quality difference across seeds: {worst_rel:.4f}")
    for f in failures:
        print("  FAIL:", f)
    print("TERAHAC VALIDATION TEST:", "PASS" if not failures else "FAIL")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
