# Cómo aprende un dinosaurio a esquivar cactus y pterodáctilos con Reinforcement Learning

Código del post de Substack de [¿Cómo un agente aprende a controlar un dinosaurio para esquivar cactus y pterodáctilos?](https://cesarzammar.substack.com/p/como-un-agente-aprende-a-controlar?r=2iqk5m):
un agente DQN que aprende a jugar al Dino de Chrome, de novato (ε=0.60) a
experto entrenado.

El proyecto está organizado en dos partes: el entrenamiento se ejecuta como
un script independiente y la aplicación carga los pesos ya entrenados.

## Archivos

| Archivo | Qué es |
|---|---|
| `dino_env.py` | El entorno original (Gymnasium + sprites). Compartido por entrenamiento y demo, para que ambos usen exactamente la misma física y recompensas. |
| `train_dqn.py` | Entrenamiento DQN: replay buffer, red objetivo, ε-greedy. Guarda pesos + curva. |
| `dino_agent.py` | La red Q (MLP 6→128→128→3) y el cargador de pesos que usa la app. |
| `app_dino.py` | La demo NiceGUI original, ahora con el modo experto conectado a la red entrenada. Sin pesos, usa la heurística de referencia y lo dice en pantalla. |
| `requirements.txt` | Dependencias (torch CPU, gymnasium, numpy, matplotlib, nicegui). |

## Cómo correrlo

Todo se maneja con `make`, con aprovisionamiento por `uv` y Python 3.12.3
(misma plantilla que mis otros proyectos):

```bash
make                 # instala uv si falta y sincroniza dependencias (uv sync)
make help            # lista todos los targets
make train           # entrena el DQN (1200 episodios por defecto)
make train EPISODES=2000 SEED=7   # con otros hiperparámetros
make demo            # corre la demo interactiva con el DQN entrenado
make decode-weights  # decodifica pesos y figura desde base64
make clean           # borra el .venv
```

Las dependencias viven en `pyproject.toml` y están fijadas en `uv.lock`.
Python 3.12.3 queda fijado en `.python-version`.

## Entrenar

```bash
make train
# o directo, si el entorno ya está sincronizado:
.venv/bin/python train_dqn.py            # 1200 episodios, CPU
.venv/bin/python train_dqn.py --episodes 2000 --seed 7
```

Salidas del entrenamiento:

- `dqn_dino.pt` — pesos del mejor agente por evaluación (los que carga la app).
- `dqn_dino_best.pt` / `dqn_dino_final.pt` — mejor y último, por separado.
- `training_curve.png` — score por episodio, media móvil (50) y evaluaciones voraces. Figura lista para el post (1200×675).
- `training_curve.csv` — los datos de la curva, por episodio.
- `training_log.json` — hiperparámetros, tiempos y resultados.
- `eval_results.json` — evaluación final, 30 episodios: agente entrenado vs novato ε=0.60.

> Nota: los pesos (`.pt`) y la figura (`.png`) son binarios y se guardan
> como base64 (`.pt.b64`, `.png.b64`) para poder versionarlos en el repo.
> Para recuperarlos:
>
> ```bash
> base64 -d dqn_dino.pt.b64 > dqn_dino.pt
> base64 -d training_curve.png.b64 > training_curve.png
> ```

## Hiperparámetros (los que se reportan en el post)

- Red: MLP 6 → 128 → 128 → 3 (Q de correr / saltar / agacharse).
- γ = 0.99, Adam lr = 1e-3, batch 64, buffer 50 000, pérdida Huber.
- ε lineal de 1.0 a 0.05 en los primeros 600 episodios; luego 0.05.
- 1 paso de gradiente cada 4 pasos del entorno, tras 1 000 pasos de calentamiento.
- Red objetivo sincronizada cada 1 000 pasos de gradiente.
- Evaluación voraz cada 100 episodios (10 episodios); el mejor por evaluación es el que se guarda.
- Recompensas (las del entorno original, sin tocar): +0.05 por paso vivo,
  +1.0 al superar un obstáculo (reemplaza el +0.05 de ese paso), −10 al chocar.
- Semilla 42 (numpy, random y torch).

## Correr la demo

```bash
make demo
# o directo:
.venv/bin/python app_dino.py
```

El indicador del modo experto muestra `DQN EXPERTO ✓ ENTRENADO` cuando cargó
`dqn_dino.pt`, y `DQN EXPERTO (heurística)` si no hay pesos.

## Resultados (corrida real, 2026-12-03, semilla 42)

- 1 200 episodios, 21 min (1 260 s), 239 177 pasos de entorno, CPU.
- Mejor evaluación: **1 100 en el episodio 1 100** — ese checkpoint es el que
  se guarda en `dqn_dino.pt`. La red final (ep. 1 200) bajó a 348.7, por eso
  se guarda el mejor checkpoint, no el último.
- Evaluación final (30 episodios, voraz, sin exploración):
  - **Entrenado: media 1 100, mín 1 100, máx 1 100 (30/30).**
  - **Novato ε=0.60: media 17.4, mediana 11.9, máx 67.5.**
- El 1 100 es el tope de la medición (5 000 pasos × 0.22 por paso): el agente
  sobrevive los 5 000 pasos sin morir en los 30 episodios. No es su límite,
  es hasta donde mide la evaluación.
- La media móvil de entrenamiento permanece baja (~65–110) aunque el agente ya
  aprendió: con ε=0.05 sigue tomando acciones al azar que lo matan. La
  evaluación voraz es la medida limpia, no el score de entrenamiento.

![Curva de aprendizaje: score por episodio, media móvil (50) y evaluaciones voraces](training_curve.png)
