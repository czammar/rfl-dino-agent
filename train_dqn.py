"""Entrena un DQN real sobre DinoGymEnv (``dino_env.py``).

Es el script aparte que pide Cesar: aquí vive TODO el entrenamiento
(replay buffer, red objetivo, epsilon-greedy, evaluación periódica) y
aquí se guardan los pesos entrenados, que luego carga la aplicación
(``app_dino.py``) a través de ``dino_agent.py``.

Uso:
    python train_dqn.py                      # 1200 episodios, ~minutos en CPU
    python train_dqn.py --episodes 2000 --seed 7

Salidas (en el mismo directorio, o en --out-dir):
    dqn_dino.pt         pesos del mejor agente por evaluación (los que carga la app)
    dqn_dino_final.pt   pesos al final del entrenamiento
    training_curve.csv  score, pasos, epsilon y evaluación por episodio
    training_curve.png  figura de la curva de aprendizaje (para el post)
    training_log.json   hiperparámetros, tiempos y resultados
    eval_results.json   evaluación final: agente entrenado vs novato (30 episodios c/u)
"""

import argparse
import csv
import json
import os
import random
import shutil
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from dino_agent import QNetwork
from dino_env import DinoGymEnv

# Matplotlib sin display (para correr en servidor / Colab sin GUI).
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Hiperparámetros (los mismos que se reportan en el post)
# ---------------------------------------------------------------------------
DEFAULTS = {
    "episodes": 1200,
    "seed": 42,
    "gamma": 0.99,
    "lr": 1e-3,
    "batch_size": 64,
    "buffer_size": 50_000,
    "warmup_steps": 1000,      # pasos aleatorios antes de empezar a entrenar
    "train_every": 4,           # 1 paso de gradiente cada 4 pasos del entorno
    "target_sync_every": 1000,  # pasos de gradiente entre sincronizaciones
    "eps_start": 1.0,
    "eps_end": 0.05,
    "eps_decay_episodes": 600,  # episodios para bajar de 1.0 a 0.05 (lineal)
    "max_steps": 5000,          # tope de pasos por episodio (~166 s de juego)
    "eval_every": 100,          # episodios entre evaluaciones
    "eval_episodes": 10,
    "final_eval_episodes": 30,
}


class ReplayBuffer:
    def __init__(self, capacity):
        self.buf = deque(maxlen=capacity)

    def push(self, s, a, r, s2, done):
        self.buf.append((s, a, r, s2, done))

    def sample(self, batch_size):
        idx = np.random.choice(len(self.buf), batch_size, replace=False)
        batch = [self.buf[i] for i in idx]
        s, a, r, s2, d = zip(*batch)
        return (
            np.array(s, dtype=np.float32),
            np.array(a, dtype=np.int64),
            np.array(r, dtype=np.float32),
            np.array(s2, dtype=np.float32),
            np.array(d, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buf)


class DQNTrainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.policy = QNetwork()
        self.target = QNetwork()
        self.target.load_state_dict(self.policy.state_dict())
        self.target.eval()
        self.opt = optim.Adam(self.policy.parameters(), lr=cfg["lr"])
        self.buffer = ReplayBuffer(cfg["buffer_size"])
        self.grad_steps = 0

    def act(self, obs, epsilon):
        if np.random.rand() < epsilon:
            return int(np.random.randint(3))
        with torch.no_grad():
            q = self.policy(torch.as_tensor(obs).unsqueeze(0))
        return int(torch.argmax(q, dim=1).item())

    def learn(self):
        cfg = self.cfg
        s, a, r, s2, d = self.buffer.sample(cfg["batch_size"])
        s_t = torch.as_tensor(s)
        a_t = torch.as_tensor(a).unsqueeze(1)
        r_t = torch.as_tensor(r).unsqueeze(1)
        s2_t = torch.as_tensor(s2)
        d_t = torch.as_tensor(d).unsqueeze(1)

        q = self.policy(s_t).gather(1, a_t)
        with torch.no_grad():
            q_next = self.target(s2_t).max(dim=1, keepdim=True)[0]
        y = r_t + cfg["gamma"] * (1 - d_t) * q_next

        loss = nn.SmoothL1Loss()(q, y)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        self.grad_steps += 1
        if self.grad_steps % cfg["target_sync_every"] == 0:
            self.target.load_state_dict(self.policy.state_dict())
        return float(loss.item())


def epsilon_for_episode(ep, cfg):
    if ep >= cfg["eps_decay_episodes"]:
        return cfg["eps_end"]
    frac = ep / cfg["eps_decay_episodes"]
    return cfg["eps_start"] + frac * (cfg["eps_end"] - cfg["eps_start"])


@torch.no_grad()
def evaluate(policy, env, n_episodes, max_steps):
    """Episodios voraces (sin exploración). Devuelve lista de scores."""
    scores = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        total = 0.0
        for _ in range(max_steps):
            q = policy(torch.as_tensor(obs).unsqueeze(0))
            action = int(torch.argmax(q, dim=1).item())
            obs, reward, terminated, _, _ = env.step(action)
            total += reward
            if terminated:
                break
        scores.append(float(env.score))
    return scores


def novice_action(obs, state):
    """Réplica exacta del modo novato de la app (ε=0.60, hold de 8 ticks).

    Sirve para la línea base honesta: novato vs entrenado, mismo entorno,
    mismo evaluador.
    """
    dist_px = obs[2] * 600.0
    if state["hold"] > 0:
        state["hold"] -= 1
        return state["act"]
    state["hold"] = 8
    if np.random.rand() < 0.60:
        act = int(np.random.choice([0, 1, 2], p=[0.55, 0.25, 0.20]))
    else:
        act = 1 if 0 < dist_px < 55 else 0
    state["act"] = act
    return act


def evaluate_novice(env, n_episodes, max_steps):
    scores = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        state = {"hold": 0, "act": 0}
        for _ in range(max_steps):
            action = novice_action(obs, state)
            obs, _, terminated, _, _ = env.step(action)
            if terminated:
                break
        scores.append(float(env.score))
    return scores


def main():
    p = argparse.ArgumentParser(description="Entrena el DQN del dinosaurio.")
    p.add_argument("--episodes", type=int, default=DEFAULTS["episodes"])
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--max-steps", type=int, default=DEFAULTS["max_steps"])
    p.add_argument("--eval-every", type=int, default=DEFAULTS["eval_every"])
    p.add_argument("--eval-episodes", type=int, default=DEFAULTS["eval_episodes"])
    p.add_argument("--final-eval-episodes", type=int, default=DEFAULTS["final_eval_episodes"])
    args = p.parse_args()

    cfg = dict(DEFAULTS)
    cfg.update(
        episodes=args.episodes,
        seed=args.seed,
        max_steps=args.max_steps,
        eval_every=args.eval_every,
        eval_episodes=args.eval_episodes,
        final_eval_episodes=args.final_eval_episodes,
    )
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(__file__))
    os.makedirs(out_dir, exist_ok=True)

    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    env = DinoGymEnv()
    trainer = DQNTrainer(cfg)

    history = []  # (episodio, score, pasos, epsilon, eval_mean o None)
    best_eval = -1.0
    best_episode = -1
    t0 = time.time()
    total_steps = 0

    for ep in range(1, cfg["episodes"] + 1):
        eps = epsilon_for_episode(ep, cfg)
        obs, _ = env.reset()
        losses = []
        steps = 0
        for _ in range(cfg["max_steps"]):
            action = trainer.act(obs, eps)
            next_obs, reward, terminated, _, _ = env.step(action)
            trainer.buffer.push(obs, action, reward, next_obs, terminated)
            obs = next_obs
            steps += 1
            total_steps += 1
            if len(trainer.buffer) >= cfg["warmup_steps"] and steps % cfg["train_every"] == 0:
                losses.append(trainer.learn())
            if terminated:
                break

        eval_mean = None
        if ep % cfg["eval_every"] == 0 or ep == cfg["episodes"]:
            eval_scores = evaluate(trainer.policy, env, cfg["eval_episodes"], cfg["max_steps"])
            eval_mean = float(np.mean(eval_scores))
            if eval_mean > best_eval:
                best_eval = eval_mean
                best_episode = ep
                torch.save(
                    trainer.policy.state_dict(),
                    os.path.join(out_dir, "dqn_dino_best.pt"),
                )

        history.append(
            {
                "episode": ep,
                "score": float(env.score),
                "steps": steps,
                "epsilon": eps,
                "eval_mean": eval_mean,
                "mean_loss": float(np.mean(losses)) if losses else None,
            }
        )
        if ep % 50 == 0 or ep == 1:
            recent = np.mean([h["score"] for h in history[-50:]])
            print(
                f"ep {ep:4d} | score {env.score:7.1f} | media ult. 50: {recent:7.1f} | "
                f"eps {eps:.2f} | eval {eval_mean if eval_mean is None else round(eval_mean, 1)} | "
                f"{time.time() - t0:.0f}s",
                flush=True,
            )

    # Pesos finales + el mejor como dqn_dino.pt (el que carga la app).
    torch.save(
        trainer.policy.state_dict(), os.path.join(out_dir, "dqn_dino_final.pt")
    )
    shutil.copy(
        os.path.join(out_dir, "dqn_dino_best.pt"),
        os.path.join(out_dir, "dqn_dino.pt"),
    )

    # Curva de aprendizaje.
    csv_path = os.path.join(out_dir, "training_curve.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["episode", "score", "steps", "epsilon", "eval_mean", "mean_loss"],
        )
        w.writeheader()
        w.writerows(history)

    eps_arr = np.array([h["episode"] for h in history])
    scores = np.array([h["score"] for h in history])
    eval_eps = [h["episode"] for h in history if h["eval_mean"] is not None]
    eval_vals = [h["eval_mean"] for h in history if h["eval_mean"] is not None]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.75), sharex=True)
    ax1.plot(eps_arr, scores, color="#94A3B8", linewidth=0.7, alpha=0.7, label="Score por episodio")
    if len(scores) >= 50:
        roll = np.convolve(scores, np.ones(50) / 50, mode="valid")
        ax1.plot(eps_arr[49:], roll, color="#2563EB", linewidth=2, label="Media móvil (50 ep.)")
    ax1.plot(eval_eps, eval_vals, "o-", color="#0EA5E9", linewidth=1.5,
             markersize=4, label="Evaluación voraz (10 ep.)")
    ax1.set_ylabel("Score")
    ax1.set_title("Curva de aprendizaje — DQN jugando Dino")
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.3)
    ax2.plot(eps_arr, [h["epsilon"] for h in history], color="#6366F1", linewidth=1.5)
    ax2.set_xlabel("Episodio")
    ax2.set_ylabel("ε")
    ax2.set_title("Exploración ε-greedy (1.0 → 0.05)")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "training_curve.png"), dpi=100)
    plt.close(fig)

    # Evaluación final: entrenado vs novato, 30 episodios cada uno.
    trainer.policy.load_state_dict(
        torch.load(os.path.join(out_dir, "dqn_dino.pt"), weights_only=True)
    )
    trained_scores = evaluate(
        trainer.policy, env, cfg["final_eval_episodes"], cfg["max_steps"]
    )
    novice_scores = evaluate_novice(env, cfg["final_eval_episodes"], cfg["max_steps"])
    eval_results = {
        "episodes": cfg["final_eval_episodes"],
        "trained_greedy": {
            "mean": float(np.mean(trained_scores)),
            "median": float(np.median(trained_scores)),
            "max": float(np.max(trained_scores)),
            "min": float(np.min(trained_scores)),
            "scores": [round(s, 1) for s in trained_scores],
        },
        "novice_eps_0.60": {
            "mean": float(np.mean(novice_scores)),
            "median": float(np.median(novice_scores)),
            "max": float(np.max(novice_scores)),
            "min": float(np.min(novice_scores)),
            "scores": [round(s, 1) for s in novice_scores],
        },
    }
    with open(os.path.join(out_dir, "eval_results.json"), "w") as f:
        json.dump(eval_results, f, indent=2)

    log = {
        "hyperparameters": cfg,
        "total_time_s": round(time.time() - t0, 1),
        "total_env_steps": total_steps,
        "best_eval_mean": best_eval,
        "best_eval_episode": best_episode,
        "final_train_mean_last_50": float(np.mean(scores[-50:])),
        "final_eval": eval_results,
        "files": [
            "dqn_dino.pt",
            "dqn_dino_best.pt",
            "dqn_dino_final.pt",
            "training_curve.csv",
            "training_curve.png",
            "eval_results.json",
        ],
    }
    with open(os.path.join(out_dir, "training_log.json"), "w") as f:
        json.dump(log, f, indent=2)

    print("\n--- Entrenamiento terminado ---")
    print(f"Tiempo total: {log['total_time_s']:.0f}s, pasos: {total_steps}")
    print(f"Mejor evaluación: {best_eval:.1f} (episodio {best_episode})")
    print(f"Media últimos 50 episodios de entrenamiento: {log['final_train_mean_last_50']:.1f}")
    print(f"Evaluación final (30 ep.): entrenado media {eval_results['trained_greedy']['mean']:.1f}, "
          f"máx {eval_results['trained_greedy']['max']:.1f} | "
          f"novato media {eval_results['novice_eps_0.60']['mean']:.1f}, "
          f"máx {eval_results['novice_eps_0.60']['max']:.1f}")


if __name__ == "__main__":
    main()
