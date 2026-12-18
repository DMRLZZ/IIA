"""Agentes tabulares: Q-learning, Expected SARSA y baseline aleatorio.

Los dos metodos principales estan implementados desde cero sobre numpy:
no se usa Stable-Baselines3 ni ninguna libreria de aprendizaje por refuerzo.
"""
import numpy as np


class RandomAgent:
    """Baseline: elige una accion uniformemente al azar."""

    name = "random"

    def __init__(self, n_actions):
        self.n_actions = int(n_actions)

    def act(self, state, rng, greedy=False):
        return int(rng.integers(self.n_actions))

    def update(self, *args, **kwargs):
        return None


class TabularAgent:
    """Base comun: tabla Q, politica epsilon-voraz y decaimiento lineal de epsilon."""

    name = "tabular"

    def __init__(self, state_shape, n_actions, alpha=0.1, gamma=0.99,
                 epsilon_start=1.0, epsilon_end=0.05, decay_fraction=0.7,
                 total_episodes=1):
        self.Q = np.zeros((state_shape[0], state_shape[1], n_actions), dtype=np.float64)
        self.n_actions = int(n_actions)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon_start = float(epsilon_start)
        self.epsilon_end = float(epsilon_end)
        self.decay_fraction = float(decay_fraction)
        self.total_episodes = int(total_episodes)
        self.epsilon = self.epsilon_start

    def epsilon_at(self, episode):
        """Epsilon lineal desde epsilon_start hasta epsilon_end en decay_fraction del entrenamiento."""
        if self.decay_fraction <= 0:
            return self.epsilon_end
        frac = min(1.0, episode / (self.decay_fraction * self.total_episodes))
        return self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)

    def act(self, state, rng, greedy=False):
        if (not greedy) and rng.random() < self.epsilon:
            return int(rng.integers(self.n_actions))
        return int(np.argmax(self.Q[state]))

    def update(self, state, action, reward, next_state, terminated):
        raise NotImplementedError


class QLearning(TabularAgent):
    """Q-learning (off-policy, TD control).

        Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]
    """

    name = "qlearning"

    def update(self, state, action, reward, next_state, terminated):
        if terminated:
            target = reward
        else:
            target = reward + self.gamma * float(np.max(self.Q[next_state]))
        self.Q[state][action] += self.alpha * (target - self.Q[state][action])


class ExpectedSARSA(TabularAgent):
    """Expected SARSA (on-policy, TD control; van Seijen et al., 2009).

        Q(s,a) <- Q(s,a) + alpha * [ r + gamma * sum_a' pi(a'|s') Q(s',a') - Q(s,a) ]

    La esperanza se toma sobre la politica epsilon-voraz que se esta siguiendo,
    con el mismo epsilon del episodio.
    """

    name = "expected_sarsa"

    def update(self, state, action, reward, next_state, terminated, epsilon=None):
        eps = self.epsilon if epsilon is None else float(epsilon)
        if terminated:
            target = reward
        else:
            q_next = self.Q[next_state]
            greedy_action = int(np.argmax(q_next))
            pi = np.full(self.n_actions, eps / self.n_actions)
            pi[greedy_action] += 1.0 - eps
            target = reward + self.gamma * float(np.dot(pi, q_next))
        self.Q[state][action] += self.alpha * (target - self.Q[state][action])
