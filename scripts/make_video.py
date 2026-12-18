#!/usr/bin/env python3
"""Vídeo corto: el agente entrenado (política voraz) jugando en MountainCar."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import gymnasium as gym
from mcar_rl.discretization import GridDiscretizer

run = json.load(open("results/raw/main/qlearning_s0.json", encoding="utf-8"))
policy = np.array(run["policy"])
disc = GridDiscretizer(run["n_pos"], run["n_vel"])

env = gym.make("MountainCar-v0")
obs, _ = env.reset(seed=10007)
positions = [float(obs[0])]
done = False
while not done:
    state = disc(obs)
    action = int(policy[state])
    obs, reward, terminated, truncated, _ = env.step(action)
    positions.append(float(obs[0]))
    done = terminated or truncated

xs = np.linspace(-1.2, 0.6, 200)
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(xs, np.sin(3 * xs), color="#555", lw=2)
ax.axhline(0, color="#ccc", lw=0.8)
goal, = ax.plot([0.5], [np.sin(1.5)], marker="*", ms=16, color="gold", zorder=5)
car, = ax.plot([], [], marker="s", ms=14, color="#1f4e79", zorder=6)
label = ax.text(0.02, 0.92, "", transform=ax.transAxes, fontsize=11)
ax.set_xlim(-1.25, 0.65)
ax.set_ylim(-1.3, 1.3)
ax.set_xlabel("Posición")
ax.set_yticks([])
ax.set_title("Política voraz aprendida (Q-learning) en MountainCar-v0")

def update(i):
    x = positions[i]
    car.set_data([x], [np.sin(3 * x)])
    label.set_text(f"paso {i}/{len(positions)-1}")
    return car, label

writer = FFMpegWriter(fps=15, bitrate=1200)
os.makedirs("figures", exist_ok=True)
with writer.saving(fig, "figures/agente_mountaincar.mp4", dpi=130):
    for i in range(len(positions)):
        update(i)
        writer.grab_frame()
print("episodio de", len(positions) - 1, "pasos; terminó en la meta:", positions[-1] >= 0.5)
