"""
Step 6: Theoretical contribution -- the "ordering-flip" perturbation bound.

From Lemma 2 of Baruah et al. (2023): in any optimal IDK cascade of
independent classifiers, adjacent classifiers K_i (before) and K_j (after)
must satisfy C_i/P_i <= C_j/P_j.

Now suppose the parameters (C_i, P_i) measured in environment "clean" are
(C_i^0, P_i^0), and in environment "degraded" they become
(C_i^0 + dC_i, P_i^0 + dP_i).

THEOREM (ordering-flip condition):
Two adjacently-ordered classifiers K_i, K_j (with C_i^0/P_i^0 <= C_j^0/P_j^0
in the clean environment) will SWAP positions in the optimal cascade for the
degraded environment if and only if:

    (C_i^0 + dC_i) / (P_i^0 + dP_i)  >  (C_j^0 + dC_j) / (P_j^0 + dP_j)

This script:
  1. States the bound symbolically for a pair of classifiers.
  2. Computes, for each adjacent pair in the clean-optimal cascade, the
     measured (dC, dP) between clean and degraded profiles.
  3. Checks whether each pair's ratio ordering flips, and reports the
     "margin" -- how close each pair was to flipping. This margin is the
     quantity to report in the paper as the robustness measure.

Usage:
    python 06_perturbation_bound.py
"""

import os
import importlib.util
import pandas as pd

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def _load_algo_module():
    module_path = os.path.join(os.path.dirname(__file__), "04_idk_cascade_algorithms.py")
    spec = importlib.util.spec_from_file_location("idk_cascade_algorithms", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


algo = _load_algo_module()


def load_classifiers(env_name):
    df = pd.read_csv(os.path.join(RESULTS_DIR, f"profile_{env_name}.csv"))
    classifiers = {}
    for _, row in df.iterrows():
        classifiers[row["classifier"]] = {
            "name": row["classifier"],
            "C": float(row["C_i_ms"]),
            "P": float(row["P_i"]),
        }
    return classifiers


def ratio(c):
    return c["C"] / c["P"]


def main():
    clean = load_classifiers("clean")
    degraded = load_classifiers("degraded")

    # Determine the clean-environment ordering (by ratio C/P), excluding
    # treating the top-accuracy classifier as deterministic (P=1) just for
    # ordering purposes here -- we use the raw measured P_i for this analysis
    # since the perturbation bound is about the ratio itself.
    names = list(clean.keys())
    ordering = sorted(names, key=lambda n: ratio(clean[n]))

    print("Clean-environment ordering (by C/P, ascending):")
    for n in ordering:
        print(f"  {n:10s} C/P = {ratio(clean[n]):.4f}  (C={clean[n]['C']:.4f}, P={clean[n]['P']:.4f})")

    print("\nDegraded-environment C/P values:")
    for n in ordering:
        print(f"  {n:10s} C/P = {ratio(degraded[n]):.4f}  (C={degraded[n]['C']:.4f}, P={degraded[n]['P']:.4f})")

    print("\n=== Adjacent-pair flip analysis ===")
    print("For each adjacent pair (K_i, K_j) in the clean ordering, check whether")
    print("C_i/P_i <= C_j/P_j continues to hold in the degraded environment.\n")

    flip_rows = []
    for idx in range(len(ordering) - 1):
        i_name, j_name = ordering[idx], ordering[idx + 1]
        ci_clean, cj_clean = ratio(clean[i_name]), ratio(clean[j_name])
        ci_deg, cj_deg = ratio(degraded[i_name]), ratio(degraded[j_name])

        held_clean = ci_clean <= cj_clean
        held_degraded = ci_deg <= cj_deg
        flipped = held_clean and not held_degraded

        margin_clean = cj_clean - ci_clean
        margin_degraded = cj_deg - ci_deg

        print(f"Pair ({i_name}, {j_name}):")
        print(f"  clean:    C/P_i={ci_clean:.4f}  C/P_j={cj_clean:.4f}  "
              f"order holds: {held_clean}  margin={margin_clean:.4f}")
        print(f"  degraded: C/P_i={ci_deg:.4f}  C/P_j={cj_deg:.4f}  "
              f"order holds: {held_degraded}  margin={margin_degraded:.4f}")
        print(f"  -> FLIPPED: {flipped}\n")

        flip_rows.append({
            "pair": f"{i_name}-{j_name}",
            "ratio_i_clean": round(ci_clean, 4),
            "ratio_j_clean": round(cj_clean, 4),
            "ratio_i_degraded": round(ci_deg, 4),
            "ratio_j_degraded": round(cj_deg, 4),
            "margin_clean": round(margin_clean, 4),
            "margin_degraded": round(margin_degraded, 4),
            "flipped": flipped,
        })

    out_df = pd.DataFrame(flip_rows)
    out_path = os.path.join(RESULTS_DIR, "perturbation_flip_analysis.csv")
    out_df.to_csv(out_path, index=False)
    print(f"Saved -> {out_path}")

    n_flips = out_df["flipped"].sum()
    if n_flips > 0:
        print(f"\n{n_flips} adjacent pair(s) FLIPPED ordering between environments.")
        print("This directly demonstrates that the statically-optimal cascade")
        print("computed for one environment is NOT optimal for the other --")
        print("supporting the case for environment-aware cascade switching.")
    else:
        print("\nNo adjacent pairs flipped. The static ordering is robust to this")
        print("degree of environmental shift. Consider:")
        print("  - increasing degradation severity in Step 2, or")
        print("  - reporting the margins as a robustness result instead")
        print("    (i.e., quantify HOW MUCH drift would be needed to flip).")


if __name__ == "__main__":
    main()
