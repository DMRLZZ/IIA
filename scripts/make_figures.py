#!/usr/bin/env python3
"""Genera las figuras y la tabla de resultados de la memoria a partir de results/raw/."""
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RAW = "results/raw"
FIG = "figures"
os.makedirs(FIG, exist_ok=True)

LABELS = {"qlearning": "Q-learning", "expected_sarsa": "Expected SARSA", "random": "Aleatorio"}
COLORS = {"qlearning": "#1f4e79", "expected_sarsa": "#c0392b", "random": "#7f8c8d"}


def load(suite):
    """Carga las ejecuciones de una suite.

    Acepta dos formatos: los JSON individuales que escribe run_experiment.py
    (results/raw/<suite>/*.json) o el fichero consolidado results/raw/runs.json
    con todas las ejecuciones de todas las suites.
    """
    combined = os.path.join(RAW, "runs.json")
    if os.path.exists(combined):
        with open(combined, encoding="utf-8") as fh:
            data = json.load(fh)
        return [dict(run, suite=suite) for run in data.get(suite, {}).values()]
    runs = []
    for path in sorted(glob.glob(os.path.join(RAW, suite, "*.json"))):
        with open(path, encoding="utf-8") as fh:
            runs.append(json.load(fh))
    return runs


def moving_average(x, w=50):
    x = np.asarray(x, dtype=float)
    if len(x) < w:
        return x
    return np.convolve(x, np.ones(w) / w, mode="valid")


def group_by(runs, key):
    out = defaultdict(list)
    for r in runs:
        out[r[key]].append(r)
    return out


def fig_learning_curves():
    runs = load("main")
    plt.figure(figsize=(7.0, 4.0))
    for method in ["qlearning", "expected_sarsa", "random"]:
        subset = [r for r in runs if r["method"] == method]
        if not subset:
            continue
        curves = [moving_average(r["episode_returns"]) for r in subset]
        n = min(len(c) for c in curves)
        arr = np.array([c[:n] for c in curves])
        x = np.arange(50, 50 + n)
        plt.plot(x, arr.mean(axis=0), color=COLORS[method],
                 label=f"{LABELS[method]} ({len(subset)} semillas)")
        plt.fill_between(x, arr.mean(axis=0) - arr.std(axis=0),
                         arr.mean(axis=0) + arr.std(axis=0),
                         color=COLORS[method], alpha=0.18)
    plt.axhline(-150, color="k", linestyle=":", linewidth=1, label="umbral de éxito (-150)")
    plt.xlabel("Episodio de entrenamiento")
    plt.ylabel("Retorno por episodio (media móvil 50)")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig1_curvas_aprendizaje.pdf"))
    plt.savefig(os.path.join(FIG, "fig1_curvas_aprendizaje.png"), dpi=150)
    plt.close()


def fig_sweep(suite, param, filename, xlabel):
    runs = load(suite)
    plt.figure(figsize=(7.0, 4.0))
    for method in ["qlearning", "expected_sarsa"]:
        subset = [r for r in runs if r["method"] == method]
        if not subset:
            continue
        values = sorted({r[param] for r in subset})
        means, stds = [], []
        for value in values:
            evals = [r["eval_mean_return"] for r in subset if r[param] == value]
            means.append(np.mean(evals))
            stds.append(np.std(evals))
        plt.errorbar(values, means, yerr=stds, marker="o", capsize=4,
                     color=COLORS[method], label=LABELS[method])
    plt.axhline(-150, color="k", linestyle=":", linewidth=1, label="umbral de éxito (-150)")
    plt.xlabel(xlabel)
    plt.ylabel("Retorno medio de evaluación (voraz)")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, filename))
    plt.savefig(os.path.join(FIG, filename.replace(".pdf", ".png")), dpi=150)
    plt.close()


def fig_vmap():
    runs = [r for r in load("main") if r.get("v_map")]
    if not runs:
        return
    run = runs[0]
    v = np.array(run["v_map"]).T  # filas = velocidad, columnas = posicion
    policy = np.array(run["policy"]).T
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
    im = axes[0].imshow(v, origin="lower", aspect="auto", cmap="viridis",
                        extent=[-1.2, 0.6, -0.07, 0.07])
    axes[0].set_xlabel("Posición")
    axes[0].set_ylabel("Velocidad")
    axes[0].set_title("V(s) = máx$_a$ Q(s,a)")
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    marker = {0: ("<", "izquierda"), 1: ("o", "nada"), 2: (">", "derecha")}
    for action, (sym, name) in marker.items():
        mask = policy == action
        axes[1].scatter(np.linspace(-1.2, 0.6, policy.shape[1])[None, :].repeat(policy.shape[0], 0)[mask],
                        np.linspace(-0.07, 0.07, policy.shape[0])[:, None].repeat(policy.shape[1], 1)[mask],
                        marker=sym, s=14, label=f"acción {action} ({name})", alpha=0.8)
    axes[1].set_xlabel("Posición")
    axes[1].set_ylabel("Velocidad")
    axes[1].set_title("Política voraz aprendida")
    axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig4_mapa_v_politica.pdf"))
    plt.savefig(os.path.join(FIG, "fig4_mapa_v_politica.png"), dpi=150)
    plt.close()


def fig_ablation():
    main_runs = load("main")
    abl_runs = load("ablation_shaping")
    if not abl_runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), sharey=True)
    for ax, (title, runs) in zip(axes, [("Sin shaping", main_runs), ("Con shaping potencial", abl_runs)]):
        for method in ["qlearning", "expected_sarsa"]:
            subset = [r for r in runs if r["method"] == method]
            if not subset:
                continue
            curves = [moving_average(r["episode_returns"]) for r in subset]
            n = min(len(c) for c in curves)
            arr = np.array([c[:n] for c in curves])
            x = np.arange(50, 50 + n)
            ax.plot(x, arr.mean(axis=0), color=COLORS[method], label=LABELS[method])
            ax.fill_between(x, arr.mean(axis=0) - arr.std(axis=0),
                            arr.mean(axis=0) + arr.std(axis=0), color=COLORS[method], alpha=0.18)
        ax.set_title(title)
        ax.set_xlabel("Episodio de entrenamiento")
        ax.grid(alpha=0.3)
        ax.axhline(-150, color="k", linestyle=":", linewidth=1)
    axes[0].set_ylabel("Retorno (media móvil 50)")
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig5_ablacion_shaping.pdf"))
    plt.savefig(os.path.join(FIG, "fig5_ablacion_shaping.png"), dpi=150)
    plt.close()


def summary_table():
    rows = []
    for suite in ["main", "ablation_shaping"]:
        runs = load(suite)
        for method in ["qlearning", "expected_sarsa", "random"]:
            subset = [r for r in runs if r["method"] == method]
            if not subset:
                continue
            evals = [r["eval_mean_return"] for r in subset]
            succ = [r["eval_success_rate"] for r in subset]
            thr = [r["episodes_to_threshold"] for r in subset if r["episodes_to_threshold"]]
            rows.append(dict(
                suite=suite, method=method, n_seeds=len(subset),
                eval_mean=round(float(np.mean(evals)), 1),
                eval_std=round(float(np.std(evals)), 1),
                success_mean=round(float(np.mean(succ)), 2),
                success_std=round(float(np.std(succ)), 2),
                episodes_to_threshold=(int(round(float(np.mean(thr)))) if thr else None),
                train_seconds=round(float(np.mean([r["train_seconds"] for r in subset])), 1),
            ))
    with open("results/summary.csv", "w", encoding="utf-8") as fh:
        fh.write("suite,method,n_seeds,eval_mean,eval_std,success_mean,success_std,episodes_to_threshold,train_seconds\n")
        for row in rows:
            fh.write(",".join(str(row[k]) for k in
                              ["suite", "method", "n_seeds", "eval_mean", "eval_std",
                               "success_mean", "success_std", "episodes_to_threshold",
                               "train_seconds"]) + "\n")
    print("results/summary.csv escrito con", len(rows), "filas")
    for row in rows:
        print(row)


if __name__ == "__main__":
    fig_learning_curves()
    fig_sweep("sweep_alpha", "alpha", "fig2_barrido_alpha.pdf", r"Tasa de aprendizaje $\alpha$")
    fig_sweep("sweep_gamma", "gamma", "fig3_barrido_gamma.pdf", r"Factor de descuento $\gamma$")
    fig_vmap()
    fig_ablation()
    summary_table()
    print("figuras generadas en", FIG)
