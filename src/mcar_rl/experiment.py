"""Bucle de entrenamiento y evaluacion de un unico experimento."""
import time

import gymnasium as gym
import numpy as np

from .agents import ExpectedSARSA, QLearning, RandomAgent
from .discretization import GridDiscretizer

ENV_ID = "MountainCar-v0"
# Semillas fijas de evaluacion: las mismas para todos los metodos y semillas de
# entrenamiento, para que la comparacion sea justa.
EVAL_SEEDS = list(range(10_000, 10_000 + 30))
SUCCESS_THRESHOLD_RETURN = -150.0  # umbral fijado a priori para "eficiencia de muestras"


def build_agent(method, state_shape, cfg, total_episodes):
    common = dict(
        state_shape=state_shape,
        n_actions=3,
        alpha=cfg["alpha"],
        gamma=cfg["gamma"],
        epsilon_start=cfg["epsilon_start"],
        epsilon_end=cfg["epsilon_end"],
        decay_fraction=cfg["decay_fraction"],
        total_episodes=total_episodes,
    )
    if method == "qlearning":
        return QLearning(**common)
    if method == "expected_sarsa":
        return ExpectedSARSA(**common)
    if method == "random":
        return RandomAgent(3)
    raise ValueError(f"metodo desconocido: {method}")


def _shaping_bonus(obs, next_obs, gamma, coef):
    """Reward shaping basado en potencial: F = gamma * phi(s') - phi(s), phi(s) = coef * |velocidad|."""
    if coef == 0.0:
        return 0.0
    return gamma * coef * abs(float(next_obs[1])) - coef * abs(float(obs[1]))


def run_single(method, seed, cfg, save_q=False):
    """Entrena un agente y lo evalua en modo voraz (epsilon = 0)."""
    rng = np.random.default_rng(seed)
    disc = GridDiscretizer(cfg["n_pos"], cfg["n_vel"])
    episodes = int(cfg["episodes"])
    agent = build_agent(method, disc.shape, cfg, episodes)
    env = gym.make(ENV_ID)

    returns = []
    start = time.perf_counter()
    for episode in range(episodes):
        if hasattr(agent, "epsilon_at"):
            agent.epsilon = agent.epsilon_at(episode)
        obs, _ = env.reset(seed=int(rng.integers(2**31 - 1)))
        state = disc(obs)
        done = False
        total = 0.0
        while not done:
            action = agent.act(state, rng)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            total += reward  # se registra siempre la recompensa original del entorno
            bonus = _shaping_bonus(obs, next_obs, cfg["gamma"], cfg["shaping_coef"])
            next_state = disc(next_obs)
            if method == "expected_sarsa":
                agent.update(state, action, reward + bonus, next_state, terminated,
                             epsilon=agent.epsilon)
            else:
                agent.update(state, action, reward + bonus, next_state, terminated)
            state = next_state
            obs = next_obs
            done = terminated or truncated
        returns.append(total)
    train_seconds = time.perf_counter() - start

    eval_returns, eval_success = evaluate(agent, disc, cfg["eval_episodes"])
    result = dict(
        method=method,
        seed=seed,
        alpha=cfg["alpha"],
        gamma=cfg["gamma"],
        shaping_coef=cfg["shaping_coef"],
        episodes=episodes,
        n_pos=cfg["n_pos"],
        n_vel=cfg["n_vel"],
        epsilon_end=cfg["epsilon_end"],
        decay_fraction=cfg["decay_fraction"],
        train_seconds=round(train_seconds, 2),
        episode_returns=[round(float(x), 2) for x in returns],
        eval_returns=[round(float(x), 2) for x in eval_returns],
        eval_mean_return=round(float(np.mean(eval_returns)), 2),
        eval_std_return=round(float(np.std(eval_returns)), 2),
        eval_success_rate=round(float(eval_success), 3),
        episodes_to_threshold=episodes_to_threshold(returns),
    )
    if save_q:
        result["v_map"] = np.max(agent.Q, axis=2).round(3).tolist()
        result["policy"] = np.argmax(agent.Q, axis=2).astype(int).tolist()
    return result


def evaluate(agent, disc, n_episodes):
    """Evaluacion separada del entrenamiento: politica voraz en episodios con semillas fijas."""
    env = gym.make(ENV_ID)
    rng = np.random.default_rng(12345)
    returns, successes = [], 0
    for seed in EVAL_SEEDS[:n_episodes]:
        obs, _ = env.reset(seed=seed)
        state = disc(obs)
        done = False
        total = 0.0
        terminated = False
        while not done:
            action = agent.act(state, rng, greedy=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            state = disc(obs)
            done = terminated or truncated
        returns.append(total)
        successes += int(terminated)
    return returns, successes / max(1, n_episodes)


def episodes_to_threshold(returns, window=50, threshold=SUCCESS_THRESHOLD_RETURN):
    """Primer episodio en el que la media movil de 50 episodios alcanza el umbral."""
    if len(returns) < window:
        return None
    arr = np.asarray(returns, dtype=float)
    moving = np.convolve(arr, np.ones(window) / window, mode="valid")
    idx = np.where(moving >= threshold)[0]
    return int(idx[0] + window - 1) if idx.size else None
