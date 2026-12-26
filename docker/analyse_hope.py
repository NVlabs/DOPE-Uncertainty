"""Spearman correlations per ensemble on the HOPE images, with own code."""
import json
import sys

import numpy as np
from scipy.stats import spearmanr

from check import add, read_mesh

MODELS = ("Corn", "Corn_full", "Corn_visii")
SETS = (("Corn", "Corn_full"), ("Corn", "Corn_visii"), ("Corn_full", "Corn_visii"), MODELS)


def main():
    with open(sys.argv[1]) as handle:
        raw = json.load(handle)
    mesh = read_mesh(sys.argv[2])
    for m in MODELS:
        seen = [n for n in raw if raw[n][m]["loc"] is not None]
        err = {n: add(mesh, (raw[n][m]["loc"], raw[n][m]["quat"]),
                      (raw[n][m]["loc gt"], raw[n][m]["quat gt"])) for n in seen}
        print("%s: detected %d of %d, median ADD %.4f m, ADD < 2 cm in %d" % (
            m, len(seen), len(raw), np.median(list(err.values())) if seen else np.nan,
            sum(e < 0.02 for e in err.values())))
        if len(seen) > 2:
            for key, sign in (("score", -1), ("GUAPO std", 1)):
                rho = spearmanr([sign * raw[n][m][key] for n in seen], list(err.values()))[0]
                print("   %-34s Spearman %6.3f (n=%d)" % (key, rho, len(seen)))
        for group in SETS:
            if m not in group:
                continue
            both = [n for n in seen if all(raw[n][g]["loc"] is not None for g in group)]
            if len(both) < 3:
                print("   %-34s only %d common frames" % ("+".join(group), len(both)))
                continue
            gap = [np.mean([add(mesh, (raw[n][a]["loc"], raw[n][a]["quat"]),
                                (raw[n][b]["loc"], raw[n][b]["quat"]))
                            for i, a in enumerate(group) for b in group[i + 1:]]) for n in both]
            rho = spearmanr(gap, [err[n] for n in both])[0]
            print("   %-34s Spearman %6.3f (n=%d)" % ("+".join(group), rho, len(both)))


if __name__ == "__main__":
    main()
