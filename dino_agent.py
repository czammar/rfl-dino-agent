"""Red DQN entrenada: carga los pesos y juega.

Este es el módulo que la aplicación (``app_dino.py``) usa para el modo
"DQN Experto". La red es la misma que entrena ``train_dqn.py``: un MLP
6 -> 128 -> 128 -> 3 que estima Q(s, a) para correr, saltar y agacharse.

Si no hay pesos entrenados (o no está instalado torch), ``load_agent``
devuelve ``None`` y la aplicación usa la heurística de referencia.
"""

import os

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - sin torch no hay red que cargar
    torch = None
    nn = None


STATE_DIM = 6
N_ACTIONS = 3
HIDDEN = 128


class QNetwork(nn.Module):
    """MLP que aproxima Q(s, a). Debe coincidir con train_dqn.py."""

    def __init__(self, state_dim=STATE_DIM, hidden=HIDDEN, n_actions=N_ACTIONS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class DQNAgent:
    """Agente voraz (greedy) sobre la red entrenada."""

    def __init__(self, weights_path, device="cpu"):
        self.net = QNetwork()
        state = torch.load(weights_path, map_location=device, weights_only=True)
        self.net.load_state_dict(state)
        self.net.eval()

    def q_values(self, obs):
        """Devuelve Q(s, a) para las 3 acciones como np.array de 3."""
        with torch.no_grad():
            x = torch.as_tensor(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
            return self.net(x).squeeze(0).numpy()

    def act(self, obs):
        return int(np.argmax(self.q_values(obs)))


def default_weights_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "dqn_dino.pt")


def load_agent(weights_path=None):
    """Carga el agente entrenado o devuelve None si no se puede."""
    if torch is None:
        return None
    path = weights_path or default_weights_path()
    if not os.path.exists(path):
        return None
    try:
        return DQNAgent(path)
    except Exception:
        return None
