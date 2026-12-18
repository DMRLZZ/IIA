"""Discretizacion del estado continuo de MountainCar-v0 en una rejilla uniforme."""
import numpy as np

# Limites del espacio de observacion de MountainCar-v0 (Gymnasium 1.4.0)
POS_MIN, POS_MAX = -1.2, 0.6      # posicion
VEL_MIN, VEL_MAX = -0.07, 0.07    # velocidad


class GridDiscretizer:
    """Convierte una observacion continua (posicion, velocidad) en un par de indices.

    La rejilla es uniforme y tiene n_pos x n_vel celdas. Los valores fuera de rango
    se recortan a la primera o ultima celda.
    """

    def __init__(self, n_pos=20, n_vel=20):
        self.n_pos = int(n_pos)
        self.n_vel = int(n_vel)

    @property
    def shape(self):
        return (self.n_pos, self.n_vel)

    def __call__(self, obs):
        p = (float(obs[0]) - POS_MIN) / (POS_MAX - POS_MIN)
        v = (float(obs[1]) - VEL_MIN) / (VEL_MAX - VEL_MIN)
        i = min(max(int(p * self.n_pos), 0), self.n_pos - 1)
        j = min(max(int(v * self.n_vel), 0), self.n_vel - 1)
        return (i, j)

    def centers(self):
        """Centro de cada celda, para dibujar mapas de V(s)."""
        pos = POS_MIN + (np.arange(self.n_pos) + 0.5) * (POS_MAX - POS_MIN) / self.n_pos
        vel = VEL_MIN + (np.arange(self.n_vel) + 0.5) * (VEL_MAX - VEL_MIN) / self.n_vel
        return pos, vel
