"""
Визуализация для отчёта. Создаёт в папке img/:
  contour.png      — линии уровня, популяция в моменты snapshots и траектория лучшего решения
  convergence.png  — сходимость (lg ошибки от числа вычислений) с моментами переключения методов
  boxplot.png      — гибрид против отдельных компонентов (серия запусков)
  surface.png      — 3D-поверхность функции

    python demo.py --func rastrigin --runs 30
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import optimizer as OPT
from functions import get_function
from run import run_once

os.makedirs("img", exist_ok=True)


def grid(tf, n=300):
    x1 = np.linspace(*tf.bounds[0], n)
    x2 = np.linspace(*tf.bounds[1], n)
    X1, X2 = np.meshgrid(x1, x2)
    Z = np.apply_along_axis(tf, 0, np.stack([X1, X2]))
    return X1, X2, Z


def plot_contour(tf, res, X1, X2, Z):
    """Две панели: вся область D и увеличение вокруг найденного решения (там видно сжатие архива)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.5))
    snaps = res.get("snapshots", [])
    colors = ["tab:red", "tab:orange", "magenta", "black"][:len(snaps)] + ["black"] * len(snaps)
    xb = np.asarray(res["x"], dtype=float)
    r = 0.12 * (tf.upper - tf.lower).max()               # половина стороны окна увеличения
    for ax, zoom in zip(axes, (False, True)):
        if zoom:
            lo, hi = np.maximum(xb - r, tf.lower), np.minimum(xb + r, tf.upper)
            g1, g2 = np.meshgrid(np.linspace(lo[0], hi[0], 250), np.linspace(lo[1], hi[1], 250))
            ZZ = np.apply_along_axis(tf, 0, np.stack([g1, g2]))
        else:
            lo, hi, g1, g2, ZZ = tf.lower, tf.upper, X1, X2, Z
        zl = np.maximum(ZZ - tf.f_star, 0.0) + 1e-9
        cs = ax.contourf(g1, g2, np.log10(zl), levels=40, cmap="viridis", alpha=0.9)
        fig.colorbar(cs, ax=ax, label="lg(f − f* + 1e−9)")
        for (nfe, name, pts), c, mk in zip(snaps, colors, "osD^v"):
            ax.scatter(pts[:, 0], pts[:, 1], s=26 if zoom else 16, color=c, marker=mk,
                       edgecolor="white", lw=0.5, label=f"{name} (NFE={nfe})")
        for p in tf.x_star:
            ax.plot(*p, "w*", ms=15, mec="k")
        ax.plot(*xb, "rx", ms=12, mew=2.5, label="найденное решение")
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
        ax.set_xlabel("x1"); ax.set_ylabel("x2")
        ax.set_title("вся область D" if not zoom else "увеличение вокруг решения")
    axes[0].legend(fontsize=7, loc="upper right")
    fig.suptitle(f"{tf.title}: архив муравьёв и решение (★ — x*)")
    fig.tight_layout(); fig.savefig("img/contour.png", dpi=140); plt.close(fig)


def plot_convergence(tf, res):
    h = np.array(res["history"], dtype=float)
    e = np.maximum((h - tf.f_star) / max(1, abs(tf.f_star)), 1e-12)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(np.arange(1, len(e) + 1), e, lw=1.6)
    for nfe, name in res.get("switches", []):
        ax.axvline(nfe, color="gray", ls="--", lw=1)
        ax.text(nfe, 0.96, f"{name} ", rotation=90, va="top", ha="right", fontsize=8,
                transform=ax.get_xaxis_transform(),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
    ax.axhline(tf.eps, color="tab:red", ls=":", label="порог успеха ε")
    ax.set_xlabel("число вычислений f"); ax.set_ylabel("нормированная ошибка лучшего решения")
    ax.set_title("Сходимость"); ax.legend(); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig("img/convergence.png", dpi=140); plt.close(fig)


def plot_box(tf, runs, nfe, variants):
    data, labels = [], []
    for label, params in variants:
        errs = []
        for s in range(1, runs + 1):
            old = dict(OPT.DEFAULTS); OPT.DEFAULTS.update(params)
            try:
                out, _ = run_once(tf, s, nfe)
            finally:
                OPT.DEFAULTS.clear(); OPT.DEFAULTS.update(old)
            errs.append(np.log10(max(out["e"], 1e-12)))
        data.append(errs); labels.append(label)
        print(f"{label:<28} доля успехов = {np.mean(np.array(errs) <= np.log10(tf.eps)):.2f}")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot(data)
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.axhline(np.log10(tf.eps), color="tab:red", ls=":", label="порог успеха ε")
    ax.set_ylabel("lg нормированной ошибки"); ax.set_title(f"Гибрид и компоненты, {runs} запусков")
    ax.legend(); fig.tight_layout(); fig.savefig("img/boxplot.png", dpi=140); plt.close(fig)


def plot_surface(X1, X2, Z, tf):
    fig = plt.figure(figsize=(6.5, 5))
    ax = fig.add_subplot(projection="3d")
    s = slice(None, None, 3)
    ax.plot_surface(X1[s, s], X2[s, s], Z[s, s], cmap="viridis", lw=0, antialiased=True)
    ax.set_title(tf.title); ax.set_xlabel("x1"); ax.set_ylabel("x2")
    fig.tight_layout(); fig.savefig("img/surface.png", dpi=140); plt.close(fig)


def plot_budget(tf, runs, budgets, variants):
    """Надёжность и точность в зависимости от бюджета: где гибрид выигрывает у компонентов."""
    sr = {l: [] for l, _ in variants}; med = {l: [] for l, _ in variants}
    for nfe in budgets:
        for label, params in variants:
            old = dict(OPT.DEFAULTS); OPT.DEFAULTS.update(params)
            try:
                E = np.array([run_once(tf, s, nfe)[0]["e"] for s in range(1, runs + 1)])
            finally:
                OPT.DEFAULTS.clear(); OPT.DEFAULTS.update(old)
            sr[label].append(np.mean(E <= tf.eps)); med[label].append(np.median(np.log10(np.maximum(E, 1e-12))))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for label, _ in variants:
        axes[0].plot(budgets, sr[label], "o-", label=label); axes[1].plot(budgets, med[label], "o-", label=label)
    for ax in axes:
        ax.set_xscale("log"); ax.set_xlabel("бюджет NFE"); ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("доля успехов"); axes[1].set_ylabel("медиана lg e")
    axes[1].axhline(np.log10(tf.eps), color="tab:red", ls=":", label="порог ε"); axes[0].legend(); axes[1].legend()
    fig.suptitle(f"Зависимость от бюджета, {runs} запусков на точку"); fig.tight_layout()
    fig.savefig("img/budget.png", dpi=140); plt.close(fig)
    for i, nfe in enumerate(budgets):
        print(f"NFE={nfe:<6d} " + " | ".join(f"{l}: SR={sr[l][i]:.2f}, lg e={med[l][i]:.1f}" for l, _ in variants))


def make_gif(tf, X1, X2, Z, nfe, path="img/archive.gif"):
    """GIF: как архив муравьёв стягивается к минимуму по мере охлаждения."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    old = dict(OPT.DEFAULTS); OPT.DEFAULTS.update(snap_every=4)
    try:
        _, res = run_once(tf, 1, nfe)
    finally:
        OPT.DEFAULTS.clear(); OPT.DEFAULTS.update(old)
    frames = [sn for sn in res["snapshots"] if "T/T0" in sn[1]]
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.contourf(X1, X2, np.log10(np.maximum(Z - tf.f_star, 0) + 1e-9), levels=40, cmap="viridis", alpha=0.9)
    for p in tf.x_star:
        ax.plot(*p, "w*", ms=14, mec="k")
    sc = ax.scatter([], [], s=22, c="red", edgecolor="white", lw=0.5)
    ttl = ax.set_title("")
    ax.set_xlim(*tf.bounds[0]); ax.set_ylim(*tf.bounds[1])

    def upd(i):
        n, name, pts = frames[i]
        sc.set_offsets(pts); ttl.set_text(f"NFE={n}   {name}")
        return sc, ttl
    FuncAnimation(fig, upd, frames=len(frames), interval=90).save(path, writer=PillowWriter(fps=11))
    plt.close(fig)
    print(f"GIF: {len(frames)} кадров -> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--func", default="rastrigin")
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--nfe", type=int, default=10_000)
    a = ap.parse_args()
    tf = get_function(a.func)
    out, res = run_once(tf, 1, a.nfe)
    print(f"x* = ({out['x1']:.6f}, {out['x2']:.6f})  f = {out['f']:.10g}  время = {out['time_s']:.4f} с")
    X1, X2, Z = grid(tf)
    plot_contour(tf, res, X1, X2, Z)
    plot_convergence(tf, res)
    plot_surface(X1, X2, Z, tf)
    plot_box(tf, a.runs, a.nfe, [
        ("гибрид ACO_R+SA", {}),
        ("только ACO_R", {"mode": "aco"}),
        ("только SA", {"mode": "sa"}),
    ])
    VARS = [("гибрид ACO_R+SA", {}), ("только ACO_R", {"mode": "aco"}), ("только SA", {"mode": "sa"})]
    plot_budget(tf, a.runs, [200, 300, 500, 1000, 2000, 5000, 10000], VARS)
    make_gif(tf, X1, X2, Z, a.nfe)
    print("Рисунки сохранены в img/")
