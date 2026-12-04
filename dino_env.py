"""Entorno del dinosaurio de Chrome (Gymnasium) + sprites pixel-art.

Este módulo es el entorno original de Cesar, separado del script de la
aplicación para que el entrenamiento y la demo compartan exactamente el
mismo entorno, la misma física y el mismo sistema de recompensas.

Unico cambio respecto al código original: en el sprite ``bird_down`` la
primera fila traía una coma (",") en vez de un punto. No afectaba nada
(solo se dibuja "#"), se corrigió por limpieza.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np


# ==============================================================================
# 1. SPRITES PIXEL-ART AUTÉNTICOS (INCLUYE T-REX CHOCADO)
# ==============================================================================
SPRITES = {
    "trex_run1": [
        ".........########",
        ".........#########",
        ".........##.######",
        ".........#########",
        ".........#####....",
        ".........#######.",
        "#......#####.....",
        "##...#######....",
        "###.###########..",
        "#############.#..",
        ".###########....",
        "..#########.....",
        "...#######.......",
        "....###..#.......",
        "....##...##......",
        "....###..........",
    ],
    "trex_run2": [
        ".........########",
        ".........#########",
        ".........##.######",
        ".........#########",
        ".........#####....",
        ".........#######.",
        "#......#####.....",
        "##...#######....",
        "###.###########..",
        "#############.#..",
        ".###########....",
        "..#########.....",
        "...#######.......",
        "....#..###.......",
        "....##..#........",
        ".........##......",
    ],
    "trex_dead": [
        ".........########",
        ".........#########",
        ".........#...#####",
        ".........#.#######",
        ".........#...#####",
        ".........#######.",
        "#......#####.....",
        "##...#######....",
        "###.###########..",
        "#############.#..",
        ".###########....",
        "..#########.....",
        "...#######.......",
        "....###..##......",
        "....##....#......",
        "....###..........",
    ],
    "trex_duck1": [
        "......................",
        "...........###########",
        "............##########",
        "#........#####.##.####",
        "###.....##############",
        ".##############.#####..",
        "..###############.######",
        "...###########........",
        ".....###..##..........",
        ".....##....##.........",
    ],
    "trex_duck2": [
        "......................",
        "...........###########",
        "............##########",
        "#........#####.##.####",
        "###.....##############",
        ".##############.#####..",
        "..###############.######",
        "...###########........",
        ".....#...###..........",
        ".....##...##..........",
    ],
    "cactus_single": [
        "....###......",
        "....####....",
        "....####..#.",
        ".#..####.###",
        "###.####.###",
        "###.####.###",
        "###.########",
        "########.###",
        ".#######....",
        "....####....",
        "....####....",
        "....####....",
        "....####....",
        "....####....",
        "....####....",
    ],
    "cactus_double": [
        "...###..........##....",
        "...###..........###...",
        "#..###..#......###..#.",
        "##.###.##..#..###.###.",
        "##.###.##.##.###.###.",
        "######.##.#######.###.",
        ".#####.##..#########.",
        "...######....####...",
        "...###..........###....",
        "...###..........###....",
        "...###..........###....",
        "...###..........###....",
        "...###..........###....",
    ],
    "bird_up": [
        "......##..........",
        "....####..........",
        "...######.........",
        "..###..###........",
        "#####..########...",
        "..################",
        ".......#########..",
        ".........#####...",
    ],
    "bird_down": [
        "...................",
        "..###.............",
        "#####.............",
        "..#############..",
        "...##############",
        ".......#########..",
        "........####......",
        ".....###..........",
    ],
    "cloud": [
        ".......#####.........",
        "...##############.....",
        ".##################..",
        "######################",
    ],
}


def build_sprite_paths(grid: list[str], scale: int = 3) -> tuple[str, int, int]:
    cmds = []
    for r, row in enumerate(grid):
        c, n = 0, len(row)
        while c < n:
            if row[c] == "#":
                start = c
                while c < n and row[c] == "#":
                    c += 1
                w = (c - start) * scale
                cmds.append(f"M{start * scale},{r * scale}h{w}v{scale}h{-w}z")
            else:
                c += 1
    return "".join(cmds), len(grid[0]) * scale, len(grid) * scale


COMPILED_SPRITES = {
    name: build_sprite_paths(grid, scale=(2 if name == "cloud" else 3))
    for name, grid in SPRITES.items()
}


# ==============================================================================
# 2. ENTORNO GYMNASIUM (PTERODÁCTILOS GARANTIZADOS SIN RACHAS)
# ==============================================================================
class DinoGymEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.action_space = spaces.Discrete(3)  # 0: Correr, 1: Saltar, 2: Agachar
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(6,), dtype=np.float32)
        self.cactus_streak = 0
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.dino_y = 0.0
        self.dino_vel = 0.0
        self.is_ducking = False
        self.speed = 8.5
        self.score = 0.0
        self.tick = 0
        self.ground_scroll = 0.0
        self.cactus_streak = 0
        self.clouds = [[140.0, 42], [380.0, 28], [560.0, 58]]
        self._spawn_obstacle(first=True)
        return self._get_obs(), {}

    def _spawn_obstacle(self, first=False):
        self.obs_x = 500.0 if first else float(np.random.randint(420, 600))

        # 45% de probabilidad de pterodáctilo desde el inicio + anti-racha (máx 2 cactus seguidos)
        force_bird = self.cactus_streak >= 2
        spawn_bird = force_bird or (np.random.rand() < 0.45)

        if not spawn_bird:
            self.cactus_streak += 1
            self.obs_kind = "cactus_single" if np.random.rand() < 0.55 else "cactus_double"
            _, self.obs_w, self.obs_h = COMPILED_SPRITES[self.obs_kind]
            self.obs_alt = 0.0
        else:
            self.cactus_streak = 0
            self.obs_kind = "bird"
            _, self.obs_w, self.obs_h = COMPILED_SPRITES["bird_up"]
            # Alturas reales: 14px (rasante, se salta) o 34/42px (media, obliga a agacharse)
            self.obs_alt = float(np.random.choice([14.0, 34.0, 42.0], p=[0.25, 0.45, 0.30]))

    def _get_obs(self):
        return np.array([
            self.dino_y / 100.0,
            self.dino_vel / 15.0,
            self.obs_x / 600.0,
            self.obs_h / 60.0,
            self.obs_alt / 60.0,
            self.speed / 16.0,
        ], dtype=np.float32)

    def step(self, action):
        self.tick += 1
        if action == 2 and self.dino_y > 0.0:
            self.dino_vel = min(self.dino_vel, -9.5)

        self.is_ducking = (action == 2 and self.dino_y == 0.0)
        if action == 1 and self.dino_y == 0.0:
            self.dino_vel = 13.8

        self.dino_y += self.dino_vel
        if self.dino_y > 0.0:
            self.dino_vel -= 0.88
        else:
            self.dino_y, self.dino_vel = 0.0, 0.0

        self.obs_x -= self.speed
        self.ground_scroll = (self.ground_scroll + self.speed) % 48
        for cloud in self.clouds:
            cloud[0] -= self.speed * 0.22
            if cloud[0] < -60:
                cloud[0] = 660.0

        self.score += 0.22
        reward = 0.05

        if self.obs_x + self.obs_w < -30:
            self._spawn_obstacle()
            self.speed = min(15.5, self.speed + 0.25)
            reward = 1.0

        dino_sprite = "trex_duck1" if self.is_ducking else "trex_run1"
        _, dw, dh = COMPILED_SPRITES[dino_sprite]
        pad = 5
        dino_left, dino_right = 65 + pad, 65 + dw - pad
        dino_bottom, dino_top_h = self.dino_y + 2, self.dino_y + dh - pad

        obs_left = 65 + self.obs_x + 4
        obs_right = 65 + self.obs_x + self.obs_w - 4
        obs_bottom = self.obs_alt + 2
        obs_top_h = self.obs_alt + self.obs_h - 3

        overlap_x = (dino_left < obs_right) and (dino_right > obs_left)
        overlap_y = (dino_bottom < obs_top_h) and (dino_top_h > obs_bottom)
        terminated = bool(overlap_x and overlap_y)

        return self._get_obs(), (-10.0 if terminated else reward), terminated, False, {}
