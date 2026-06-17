"""
Step 4: Reusable implementations of the IDK cascade algorithms from
Baruah, Burns, Davis, Wu (2023), "Optimally ordering IDK classifiers
subject to deadlines", Real-Time Systems 59:1-34.

Implements:
  - Lemma 1: expected duration of a given IDK cascade ordering
  - Algorithm 1 (OptOrderIndependent): optimal ordering for independent
    classifiers, by sorting on C_i / P_i  (Theta(n log n))
  - Algorithm 4 (OptOrderMixed, deadline DP for independent classifiers):
    optimal ordering subject to a hard deadline D, via dynamic programming

A classifier is represented as a dict: {"name": str, "C": float, "P": float}.
The deterministic classifier (P == 1.0) is always last.

Usage (sanity check against Example 2 / Example 7 from the paper):
    python 04_idk_cascade_algorithms.py
"""

from typing import List, Dict
import math


def expected_duration(cascade: List[Dict]) -> float:
    """Lemma 1: expected duration of an ordered IDK cascade."""
    total = 0.0
    prod_fail = 1.0
    for k in cascade:
        total += prod_fail * k["C"]
        prod_fail *= (1.0 - k["P"])
    return total


def opt_order_independent(classifiers: List[Dict]) -> List[Dict]:
    """
    Algorithm 1 (OptOrderIndependent).
    Sort by C_i / P_i ascending. The deterministic classifier (P=1) will
    naturally sort last among "useful" classifiers since C_i/1 = C_i, but
    per the paper we explicitly:
      1. compute ratio C_i / P_i for all i
      2. sort ascending
      3. drop any IDK classifier whose ratio exceeds that of the
         deterministic classifier (it would never be used)
    """
    det = [k for k in classifiers if math.isclose(k["P"], 1.0)]
    non_det = [k for k in classifiers if not math.isclose(k["P"], 1.0)]

    if not det:
        raise ValueError("No deterministic classifier (P=1) found; "
                         "expected duration would be infinite without one.")
    # if multiple deterministic classifiers, keep the one with smallest C
    det_classifier = min(det, key=lambda k: k["C"])
    det_ratio = det_classifier["C"] / det_classifier["P"]

    ranked = sorted(non_det, key=lambda k: k["C"] / k["P"])
    # discard classifiers whose ratio exceeds the deterministic classifier's ratio
    useful = [k for k in ranked if (k["C"] / k["P"]) <= det_ratio]

    return useful + [det_classifier]


def opt_order_deadline_independent(classifiers: List[Dict], D: float):
    """
    Algorithm 4 (deadline-constrained DP for independent classifiers),
    Section 6.1 of the paper.

    Pre-condition: classifiers sorted by non-decreasing C_i / P_i, with the
    deterministic classifier last (we sort internally).

    Returns (best_cascade: List[Dict], best_expected_duration: float).

    E(k, d) = min expected duration achievable using classifiers
              K_k, K_{k+1}, ..., K_n, with total duration <= d.

    E(k, d) = min( E(k+1, d),                          # skip K_k
                    C_k + (1-P_k) * E(k+1, d - C_k) )  # use K_k
    Base case: E(n, d) = C_n if d >= C_n else inf  (K_n deterministic, last)
    """
    det = [k for k in classifiers if math.isclose(k["P"], 1.0)]
    non_det = [k for k in classifiers if not math.isclose(k["P"], 1.0)]
    if not det:
        raise ValueError("No deterministic classifier (P=1) found.")
    det_classifier = min(det, key=lambda k: k["C"])

    ranked = sorted(non_det, key=lambda k: k["C"] / k["P"])
    det_ratio = det_classifier["C"] / det_classifier["P"]
    ranked = [k for k in ranked if (k["C"] / k["P"]) <= det_ratio]

    seq = ranked + [det_classifier]
    n = len(seq)

    # We use a fine-grained discretization of the deadline axis.
    # D and all C_i should be expressed in the same units (e.g. ms),
    # use a resolution that keeps the table small but accurate enough.
    resolution = 0.01  # ms resolution; adjust if C_i values are larger
    D_steps = int(round(D / resolution))

    NEG_INF = float("inf")

    # E[k][d] for k = n..1 (1-indexed in paper, here 0-indexed: seq[0..n-1])
    # We'll store E as dict keyed by (k_index, d_step) -> (value, choice)
    # choice: 'skip' or 'use'
    E = {}
    choice = {}

    def c_steps(c):
        return int(round(c / resolution))

    # base case k = n-1 (last classifier, deterministic)
    Cn = c_steps(seq[-1]["C"])
    for d in range(D_steps + 1):
        if d >= Cn:
            E[(n - 1, d)] = seq[-1]["C"]
        else:
            E[(n - 1, d)] = NEG_INF
        choice[(n - 1, d)] = "use"  # must use deterministic classifier

    # iterate k = n-2 down to 0
    for k in range(n - 2, -1, -1):
        Ck = c_steps(seq[k]["C"])
        Pk = seq[k]["P"]
        for d in range(D_steps + 1):
            skip_val = E[(k + 1, d)]
            if d - Ck >= 0:
                rest = E.get((k + 1, d - Ck), NEG_INF)
                use_val = seq[k]["C"] + (1 - Pk) * rest if rest != NEG_INF else NEG_INF
            else:
                use_val = NEG_INF

            if use_val < skip_val:
                E[(k, d)] = use_val
                choice[(k, d)] = "use"
            else:
                E[(k, d)] = skip_val
                choice[(k, d)] = "skip"

    best_value = E[(0, D_steps)]

    # reconstruct cascade
    cascade = []
    k, d = 0, D_steps
    while k < n:
        if choice[(k, d)] == "use":
            cascade.append(seq[k])
            d -= c_steps(seq[k]["C"])
        k += 1

    return cascade, best_value


# ---------------------------------------------------------------------------
# Sanity checks against the worked examples in the paper
# ---------------------------------------------------------------------------
def _sanity_checks():
    print("=== Sanity check: Example 2 (independent classifiers, no deadline) ===")
    classifiers = [
        {"name": "K1", "C": 5, "P": 0.60},
        {"name": "K2", "C": 3, "P": 0.20},
        {"name": "K3", "C": 10, "P": 1.00},
    ]
    cascade = opt_order_independent(classifiers)
    names = [k["name"] for k in cascade]
    dur = expected_duration(cascade)
    print(f"  Optimal cascade: {names}  (expected paper result: ['K1','K3'])")
    print(f"  Expected duration: {dur}  (expected paper result: 9.0)")
    assert names == ["K1", "K3"], "Mismatch with paper Example 2!"
    assert math.isclose(dur, 9.0), "Duration mismatch with paper Example 2!"
    print("  PASSED\n")

    print("=== Sanity check: Example 7 (deadline DP, independent classifiers) ===")
    # From Table 6 in the paper: K1=(C=3,P=0.6)? We reconstruct plausible
    # parameters matching the E(k,d) table behaviour described in text.
    # The paper's Example 7 isn't fully given with explicit (C,P) in the
    # extracted text, so this block is a placeholder structural test only:
    # verify the DP runs and returns a feasible cascade for a toy instance.
    classifiers2 = [
        {"name": "K1", "C": 2, "P": 0.5},
        {"name": "K2", "C": 3, "P": 0.7},
        {"name": "K3", "C": 4, "P": 0.9},
        {"name": "K4", "C": 10, "P": 1.0},
    ]
    cascade2, val2 = opt_order_deadline_independent(classifiers2, D=15)
    names2 = [k["name"] for k in cascade2]
    print(f"  Cascade for D=15: {names2}, expected duration={val2:.4f}")
    print("  (structural test only — runs without error)")
    print("  PASSED\n")


if __name__ == "__main__":
    _sanity_checks()
