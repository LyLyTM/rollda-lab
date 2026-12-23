"""Eight exact tables for rollda-lab.  Run: python3 -m benchmarks.bench"""

from fractions import Fraction as F

from rollda.core import (
    dobrushin, peaked_prior, revision_stats, transition, window_smooth_tv,
    window_tv_all,
)


def pct(x):
    return f"{100 * float(x):.3f}%"


def table1():
    print("== 1. Window vs full filtering, parity obs q=0.1, T=10 ==")
    print("eps   Dobrushin | " + "  ".join(f"W={W}" for W in (1, 2, 3, 5, 8)))
    for eps in (F(0), F(1, 10), F(1, 4), F(1, 2), F(9, 10)):
        r = window_tv_all(eps, 10, [1, 2, 3, 5, 8])
        print(f"{float(eps):.2f}  {float(dobrushin(transition(eps))):.3f}    | "
              + "  ".join(pct(r[W][0]) for W in (1, 2, 3, 5, 8))
              + "   (expected TV; max W=1 "
              + pct(r[1][1]) + ")")


def table2():
    print("\n== 2. Observation type / noise, eps=0.1, T=7 ==")
    for kind in ("parity", "alarm", "exact"):
        for q in (F(1, 10), F(3, 10)):
            r = window_tv_all(F(1, 10), 7, [1, 2, 3, 5], 1, kind, q)
            print(f"{kind:6s} q={float(q):.1f}: "
                  + "  ".join(f"W={W} {pct(r[W][0])}" for W in (1, 2, 3, 5)))


def table3():
    print("\n== 3. Sparse observations, eps=0.1, T=12, parity q=0.1 ==")
    for k in (1, 2, 3, 4, 6):
        r = window_tv_all(F(1, 10), 12, [2, 4, 6, 9], k)
        print(f"every {k}: "
              + "  ".join(f"W={W} {pct(r[W][0])}" for W in (2, 4, 6, 9)))


def table4():
    print("\n== 4. Restart prior at window edge, eps=0.1, T=10, parity ==")
    for label, prior in (("uniform", None),
                         ("peaked 0.7 on x=0", peaked_prior(0, F(7, 10))),
                         ("certain x=0", peaked_prior(0, F(1)))):
        r = window_tv_all(F(1, 10), 10, [1, 2, 3, 5], 1, "parity",
                          F(1, 10), prior)
        print(f"{label:18s}: "
              + "  ".join(f"W={W} {pct(r[W][0])}" for W in (1, 2, 3, 5)))


def table5():
    print("\n== 5. Editable history: revision of frame T-lag, eps=0.1 ==")
    for label, kw in (("parity dense T=8", dict(T=8)),
                      ("alarm dense T=8", dict(T=8, kind="alarm")),
                      ("parity sparse k=3 T=9", dict(T=9, k=3))):
        for lag in (1, 2, 3, 5):
            if lag >= kw["T"]:
                continue
            r = revision_stats(F(1, 10), lag=lag, **kw)
            print(f"{label:22s} lag={lag}: revision TV {pct(r['rev_tv'])}, "
                  f"true-state mass {pct(r['mass_filt'])} -> "
                  f"{pct(r['mass_smooth'])}, MAP {pct(r['map_filt'])} -> "
                  f"{pct(r['map_smooth'])}")


def table6():
    print("\n== 6. Window smoother vs full smoother, eps=0.1, T=8, parity ==")
    for W in (2, 4, 6):
        row = []
        for lag in (1, 2, 4, 6):
            row.append(f"lag={lag} {pct(window_smooth_tv(F(1, 10), 8, W, lag))}")
        print(f"W={W}: " + "  ".join(row)
              + "   (lag>W: frame left window, filter estimate kept)")


def table7():
    print("\n== 7. Limiting window: fixed W, growing T, eps=0.1, parity ==")
    for W in (1, 2, 3):
        vals = []
        for T in (6, 8, 10, 12):
            r = window_tv_all(F(1, 10), T, [W])
            vals.append(f"T={T} {pct(r[W][0])}")
        print(f"W={W}: " + "  ".join(vals))


def table8():
    print("\n== 8. Window length needed for expected TV below threshold ==")
    print("parity q=0.1, T=12; frames retained = W instead of T=12")
    for eps in (F(0), F(1, 10), F(1, 4), F(1, 2)):
        for k in (1, 3):
            r = window_tv_all(eps, 12, list(range(1, 10)), k)
            need = {}
            for thr in (F(1, 100), F(1, 1000)):
                ok = [W for W in range(1, 10) if r[W][0] < thr]
                need[thr] = ok[0] if ok else None
            print(f"eps={float(eps):.2f} every {k}: W for <1% = "
                  f"{need[F(1, 100)]}, for <0.1% = {need[F(1, 1000)]}")


if __name__ == "__main__":
    for fn in (table1, table2, table3, table4, table5, table6, table7,
               table8):
        fn()
