"""Numerical illustrations for a finite-state MFG."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)


def F(x: float, S: float, B: float, eta: float) -> float:
    return eta * np.log(x / (1.0 - x)) - B * x + S


def bisection_root(a: float, b: float, S: float, B: float, eta: float) -> float:
    fa = F(a, S, B, eta)
    fb = F(b, S, B, eta)
    if abs(fa) < 1e-13:
        return a
    if abs(fb) < 1e-13:
        return b
    if fa * fb > 0:
        raise ValueError("interval does not bracket a root")
    lo, hi = a, b
    flo = fa
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        fm = F(mid, S, B, eta)
        if abs(fm) < 1e-13 or (hi - lo) < 1e-13:
            return mid
        if flo * fm <= 0:
            hi = mid
        else:
            lo = mid
            flo = fm
    return 0.5 * (lo + hi)


def equilibria(S: float, B: float, eta: float) -> list[float]:
    eps = 1e-8
    if B <= 4.0 * eta:
        return [bisection_root(eps, 1.0 - eps, S, B, eta)]

    disc = np.sqrt(1.0 - 4.0 * eta / B)
    x_minus = 0.5 * (1.0 - disc)
    x_plus = 0.5 * (1.0 + disc)
    intervals = [(eps, x_minus), (x_minus, x_plus), (x_plus, 1.0 - eps)]
    roots: list[float] = []
    for a, b in intervals:
        fa = F(a, S, B, eta)
        fb = F(b, S, B, eta)
        if abs(fa) < 1e-9:
            roots.append(a)
        elif abs(fb) < 1e-9:
            roots.append(b)
        elif fa * fb < 0:
            roots.append(bisection_root(a, b, S, B, eta))
    return sorted(set(round(r, 12) for r in roots))


def thresholds(B: float, eta: float) -> tuple[float, float, float, float]:
    disc = np.sqrt(1.0 - 4.0 * eta / B)
    x_minus = 0.5 * (1.0 - disc)
    x_plus = 0.5 * (1.0 + disc)
    S_minus = B * x_minus - eta * np.log(x_minus / (1.0 - x_minus))
    S_plus = B * x_plus - eta * np.log(x_plus / (1.0 - x_plus))
    return x_minus, x_plus, S_minus, S_plus


def welfare(x: float, S: float, B: float) -> float:
    return B * x * x + S * (1.0 - x)


def stable(x: float, B: float, eta: float) -> bool:
    return B * x * (1.0 - x) < eta


def branch_data(S_grid: np.ndarray, B: float, eta: float):
    stable_points = []
    unstable_points = []
    for S in S_grid:
        for x in equilibria(float(S), B, eta):
            if stable(x, B, eta):
                stable_points.append((S, x))
            else:
                unstable_points.append((S, x))
    return np.array(stable_points), np.array(unstable_points)


def plot_branches(B: float, eta: float) -> None:
    x_minus, x_plus, S_minus, S_plus = thresholds(B, eta)
    S_grid = np.linspace(0.6, 3.4, 500)
    stable_points, unstable_points = branch_data(S_grid, B, eta)

    plt.figure(figsize=(6.2, 4.1))
    plt.axvspan(S_minus, S_plus, color="#d9e9ff", alpha=0.55, lw=0)
    if len(stable_points):
        plt.scatter(stable_points[:, 0], stable_points[:, 1], s=8, color="#2f5d8c", label="stable")
    if len(unstable_points):
        plt.scatter(
            unstable_points[:, 0],
            unstable_points[:, 1],
            s=8,
            color="#8c3f3f",
            label="unstable",
        )
    plt.axvline(S_minus, color="0.25", ls=":", lw=1.1)
    plt.axvline(S_plus, color="0.25", ls=":", lw=1.1)
    plt.scatter(
        [S_minus, S_plus],
        [x_minus, x_plus],
        s=42,
        facecolors="white",
        edgecolors="black",
        linewidths=1.1,
        zorder=5,
    )
    plt.text(S_minus - 0.035, 0.05, r"$S_-$", ha="right", va="bottom")
    plt.text(S_plus + 0.035, 0.05, r"$S_+$", ha="left", va="bottom")
    plt.xlabel(r"AI attractiveness $S$")
    plt.ylabel(r"human-centered fraction $x$")
    plt.title(r"Stationary MFG equilibria")
    plt.ylim(-0.03, 1.03)
    plt.xlim(S_grid.min(), S_grid.max())
    plt.legend(frameon=False, loc="center left", bbox_to_anchor=(0.52, 0.56))
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_mfg_branches.pdf")
    plt.close()


def plot_welfare(B: float, eta: float) -> None:
    _, _, S_minus, S_plus = thresholds(B, eta)
    S_grid = np.linspace(S_minus + 1e-3, S_plus - 1e-3, 260)
    low = []
    high = []
    welfare_ratio = []
    for S in S_grid:
        roots = equilibria(float(S), B, eta)
        xs = [x for x in roots if stable(x, B, eta)]
        if len(xs) != 2:
            continue
        x_l, x_h = xs[0], xs[-1]
        w_l = welfare(x_l, S, B)
        w_h = welfare(x_h, S, B)
        low.append((S, w_l))
        high.append((S, w_h))
        welfare_ratio.append((S, w_h / w_l))
    low = np.array(low)
    high = np.array(high)
    welfare_ratio = np.array(welfare_ratio)

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    axes[0].plot(high[:, 0], high[:, 1], color="#2f5d8c", lw=2, label=r"$W(x_H)$")
    axes[0].plot(low[:, 0], low[:, 1], color="#8c3f3f", lw=2, label=r"$W(x_L)$")
    axes[0].set_xlabel(r"AI attractiveness $S$")
    axes[0].set_ylabel("material welfare")
    axes[0].set_title("Welfare of stable equilibria")
    axes[0].legend(frameon=False)

    axes[1].plot(welfare_ratio[:, 0], welfare_ratio[:, 1], color="#3d6f4b", lw=2)
    axes[1].axhline(1.0, color="0.55", ls=":", lw=1)
    axes[1].set_xlabel(r"AI attractiveness $S$")
    axes[1].set_ylabel(r"$W(x_H)/W(x_L)$")
    axes[1].set_title("Stable welfare ratio")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_mfg_welfare_poa.pdf")
    plt.close(fig)


def plot_regulation(B: float, eta: float) -> None:
    x_minus, _, S_minus, _ = thresholds(B, eta)
    S_base = 2.25
    rho_c = S_base - S_minus
    rho_grid = np.linspace(0.0, 1.15 * rho_c, 320)
    low_branch = []
    high_branch = []
    selected = []
    for rho in rho_grid:
        S_eff = S_base - rho
        roots = equilibria(float(S_eff), B, eta)
        xs = [x for x in roots if stable(x, B, eta)]
        low_branch.append((rho, xs[0] if len(xs) == 2 else np.nan))
        high_branch.append((rho, xs[-1] if xs else np.nan))
        if len(xs) == 2:
            selected.append((rho, xs[0]))
        else:
            selected.append((rho, xs[-1]))
    low_branch = np.array(low_branch)
    high_branch = np.array(high_branch)
    selected = np.array(selected)
    selected_low = selected[selected[:, 0] < rho_c]
    selected_high = selected[selected[:, 0] > rho_c]
    high_after_jump = selected_high[0, 1] if len(selected_high) else np.nan

    plt.figure(figsize=(6.2, 4.1))
    plt.plot(high_branch[:, 0], high_branch[:, 1], color="#2f5d8c", lw=2, label="human-centered branch")
    plt.plot(low_branch[:, 0], low_branch[:, 1], color="#8c3f3f", lw=2, label="high-reliance branch")
    plt.plot(selected_low[:, 0], selected_low[:, 1], color="0.1", lw=1.5, ls="--", label="trap-selected path")
    if len(selected_high):
        plt.plot(selected_high[:, 0], selected_high[:, 1], color="0.1", lw=1.5, ls="--")
        plt.annotate(
            "",
            xy=(rho_c, high_after_jump),
            xytext=(rho_c, x_minus),
            arrowprops={"arrowstyle": "->", "color": "0.1", "lw": 1.2, "linestyle": "--"},
        )
    plt.axvline(rho_c, color="0.25", ls=":", lw=1.1)
    plt.text(rho_c + 0.015, 0.08, r"$\rho_c=S-S_-$", rotation=90, va="bottom")
    plt.xlabel(r"regulatory offset $\rho$")
    plt.ylabel(r"human-centered fraction $x$")
    plt.title(r"Regulatory offset removes the low-$x$ trap")
    plt.ylim(-0.03, 1.03)
    plt.legend(frameon=False, loc="center left", bbox_to_anchor=(0.08, 0.48))
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_mfg_regulation.pdf")
    plt.close()


def main() -> None:
    B = 4.0
    eta = 0.5
    x_minus, x_plus, S_minus, S_plus = thresholds(B, eta)
    print(f"B={B:g}, eta={eta:g}")
    print(f"x_minus={x_minus:.6f}, x_plus={x_plus:.6f}")
    print(f"S_minus={S_minus:.6f}, S_plus={S_plus:.6f}")
    print(f"bistable width={S_plus - S_minus:.6f}")
    baseline_S = 2.25
    baseline_roots = equilibria(baseline_S, B, eta)
    print("baseline S=2.25 equilibria:", ", ".join(f"{x:.6f}" for x in baseline_roots))
    residuals = [abs(F(x, baseline_S, B, eta)) for x in baseline_roots]
    print("baseline residuals |F|:", ", ".join(f"{r:.2e}" for r in residuals))
    if len(baseline_roots) == 3:
        w_low = welfare(baseline_roots[0], baseline_S, B)
        w_high = welfare(baseline_roots[-1], baseline_S, B)
        print(
            f"baseline welfare W_L={w_low:.6f}, W_H={w_high:.6f}, "
            f"WR={w_high / w_low:.6f}, stablePoA={max(baseline_S, B) / w_low:.6f}"
        )
    print(f"s_c=S_plus-S={S_plus - baseline_S:.6f}")
    print(f"rho_c=S-S_minus={baseline_S - S_minus:.6f}")
    plot_branches(B, eta)
    plot_welfare(B, eta)
    plot_regulation(B, eta)
    print("saved figures to", FIG_DIR)


if __name__ == "__main__":
    main()
