#!/usr/bin/env python3
"""Ejecuta (o reanuda) un conjunto de experimentos definido en un YAML.

Ejemplos:
    python scripts/run_experiment.py --config configs/main.yaml
    python scripts/run_experiment.py --config configs/sweep_alpha.yaml --max-seconds 100

Cada ejecucion se guarda en results/raw/<suite>/<run_id>.json y, si el fichero ya
existe, se salta: el script se puede cortar y relanzar sin perder trabajo.
"""
import argparse
import itertools
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from mcar_rl.experiment import run_single  # noqa: E402
from mcar_rl.utils import load_config, save_json  # noqa: E402


def build_runs(cfg):
    grid = cfg.get("grid") or {}
    keys = list(grid.keys())
    combos = list(itertools.product(*[grid[k] for k in keys])) if keys else [()]
    runs = []
    for method in cfg["methods"]:
        for combo in combos:
            params = dict(zip(keys, combo))
            for seed in cfg["seeds"]:
                runs.append((method, params, seed))
    return runs


def run_id(method, params, seed):
    parts = [method]
    for key, value in params.items():
        parts.append(f"{key[:2]}{value}")
    if params.get("shaping_coef"):
        parts.append(f"sh{params['shaping_coef']}")
    parts.append(f"s{seed}")
    return "_".join(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--base", default="configs/base.yaml")
    parser.add_argument("--out", default="results/raw")
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="Presupuesto de tiempo para esta llamada (se corta entre ejecuciones).")
    args = parser.parse_args()

    base = load_config(args.base)
    cfg = dict(base)
    cfg.update({k: v for k, v in load_config(args.config).items() if k != "overrides"})
    cfg.update(load_config(args.config).get("overrides") or {})

    suite = cfg["suite"]
    out_dir = os.path.join(args.out, suite)
    os.makedirs(out_dir, exist_ok=True)
    save_q = cfg.get("save_q_for")
    start = time.time()
    done = skipped = 0
    for method, params, seed in build_runs(cfg):
        run_cfg = dict(cfg)
        run_cfg.update(params)
        rid = run_id(method, params, seed)
        path = os.path.join(out_dir, rid + ".json")
        if os.path.exists(path):
            skipped += 1
            continue
        if args.max_seconds and time.time() - start > args.max_seconds:
            print(f"[corte] presupuesto agotado tras {done} ejecuciones nuevas")
            break
        keep_q = bool(save_q) and save_q == f"{method}:{seed}"
        t0 = time.time()
        result = run_single(method, seed, run_cfg, save_q=keep_q)
        result["suite"] = suite
        result["run_id"] = rid
        save_json(result, path)
        done += 1
        print(f"{suite}/{rid}: eval={result['eval_mean_return']:.1f} "
              f"exito={result['eval_success_rate']:.2f} ({time.time() - t0:.1f}s)", flush=True)
    print(f"terminado: {done} nuevas, {skipped} ya existentes, {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
