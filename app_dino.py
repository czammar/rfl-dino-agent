"""Aplicación interactiva del Dino con el DQN ya entrenado.

Es el código original de Cesar, con dos cambios:

1. El entorno y los sprites viven en ``dino_env.py`` (mismo entorno que
   usa el entrenamiento, sin duplicar código).
2. El modo "DQN Experto" ahora carga la red entrenada por
   ``train_dqn.py`` (``dqn_dino.pt``) a través de ``dino_agent.py``.
   Si no hay pesos (o no está torch instalado), usa la heurística de
   referencia de antes y el letrero lo dice.

Correcciones menores respecto al original:
- El panel del tensor de estado ahora muestra las 6 componentes,
  incluida ``obs_h`` (altura del obstáculo), que antes faltaba.
- El contador de episodio también sube cuando choca el DQN, no solo
  el novato y el manual.

Uso:
    python app_dino.py        # abre la demo en el navegador
    # (primero entrena con: python train_dqn.py)
"""

import numpy as np
from nicegui import ui

from dino_env import COMPILED_SPRITES, DinoGymEnv

try:
    from dino_agent import load_agent
except ImportError:
    load_agent = None

TRAINED_AGENT = load_agent() if load_agent is not None else None
EXPERT_IS_TRAINED = TRAINED_AGENT is not None


# ==============================================================================
# 3. LÓGICA DE LOS 3 MODOS + RENDER SVG EN GRIS Y AZUL
# ==============================================================================
env = DinoGymEnv()
obs, _ = env.reset()

state = {
    "mode": "dqn",
    "jump_buffer": 0,
    "duck_held": False,
    "hitboxes": True,
    "raycast": True,
    "dark": False,
    "episode": 800,
    "hi_score": 0,
    "crash_timer": 0,
    "exploring": False,
    "novice_hold": 0,
    "novice_act": 0,
    "novice_q": [0.4, 0.1, -0.1],
}


def compute_agent_action(obs_vec):
    dist_px = obs_vec[2] * 600.0
    alt_px = obs_vec[4] * 60.0

    if state["mode"] == "manual":
        state["exploring"] = False
        if state["jump_buffer"] > 0:
            state["jump_buffer"] -= 1
            if env.dino_y == 0.0:
                state["jump_buffer"] = 0
                return 1, [0.0, 1.0, 0.0]
        if state["duck_held"]:
            return 2, [0.0, 0.0, 1.0]
        return 0, [1.0, 0.0, 0.0]

    if state["mode"] == "novice":
        if state["novice_hold"] > 0:
            state["novice_hold"] -= 1
            return state["novice_act"], state["novice_q"]

        state["novice_hold"] = 8
        if np.random.rand() < 0.60:
            state["exploring"] = True
            act = int(np.random.choice([0, 1, 2], p=[0.55, 0.25, 0.20]))
            q = list(np.random.uniform(-0.6, 0.6, size=3))
            q[act] = 1.15
        else:
            state["exploring"] = False
            if 0 < dist_px < 55:
                q = [0.20, 0.85, 0.10]
            else:
                q = [0.75, 0.15, -0.10]
            act = int(np.argmax(q))

        state["novice_act"] = act
        state["novice_q"] = q
        return act, q

    # DQN Experto: red entrenada (train_dqn.py). Sin pesos, heurística de referencia.
    state["exploring"] = False
    if TRAINED_AGENT is not None:
        q = [float(v) for v in TRAINED_AGENT.q_values(obs_vec)]
        return int(np.argmax(q)), q
    trigger_dist = 95 + env.speed * 4.5
    if 0 < dist_px < trigger_dist and alt_px < 22:
        q = [0.12, 2.75, -0.90]
    elif -25 < dist_px < (trigger_dist + 20) and alt_px >= 22:
        q = [-0.60, -1.50, 2.45]
    else:
        q = [1.85, 0.08, -0.15]
    return int(np.argmax(q)), q


def render_svg() -> str:
    dark = state["dark"]
    bg = "#0F172A" if dark else "#E2E8F0"
    border_col = "#334155" if dark else "#CBD5E1"
    ink = "#F1F5F9" if dark else "#1E293B"
    muted = "#334155" if dark else "#CBD5E1"
    accent_blue = "#38BDF8" if dark else "#2563EB"
    dino_box_col = "#0EA5E9" if dark else "#0284C7"
    obs_box_col = "#6366F1" if dark else "#4F46E5"

    ground_y = 212
    crashed = state["crash_timer"] > 0

    leg_frame = (env.tick // 3) % 2
    if crashed:
        dino_key = "trex_dead"
    elif env.dino_y > 0:
        dino_key = "trex_run1"
    elif env.is_ducking:
        dino_key = "trex_duck1" if leg_frame == 0 else "trex_duck2"
    else:
        dino_key = "trex_run1" if leg_frame == 0 else "trex_run2"

    dino_path, dw, dh = COMPILED_SPRITES[dino_key]
    dino_x = 65
    dino_top = ground_y - dh - env.dino_y + 3

    if env.obs_kind == "bird":
        obs_key = "bird_up" if ((env.tick // 5) % 2 == 0) else "bird_down"
        obs_color = "#0284C7" if not dark else "#38BDF8"
    else:
        obs_key = env.obs_kind
        obs_color = "#1D4ED8" if not dark else "#60A5FA"

    obs_path, ow, oh = COMPILED_SPRITES[obs_key]
    obs_x = 65 + env.obs_x
    obs_top = ground_y - oh - env.obs_alt + 3
    cloud_path, _, _ = COMPILED_SPRITES["cloud"]

    mode_tag = {
        "dqn": "DQN EXPERTO ✓ ENTRENADO" if EXPERT_IS_TRAINED else "DQN EXPERTO (heurística)",
        "novice": "NOVATO ε=0.60",
        "manual": "CONTROL MANUAL",
    }[state["mode"]]

    svg = [
        f'<svg viewBox="0 0 640 250" width="100%" height="250" '
        f'style="background:{bg}; border-radius:10px; border:1px solid {border_col}; shape-rendering:crispEdges;">',
    ]

    for cx, cy in env.clouds:
        svg.append(f'<g transform="translate({cx:.1f},{cy})" fill="{muted}"><path d="{cloud_path}"/></g>')

    svg.append(f'<line x1="16" y1="{ground_y}" x2="624" y2="{ground_y}" stroke="{ink}" stroke-width="2"/>')
    for i in range(15):
        px = 16 + ((i * 48 - env.ground_scroll) % 600)
        w_pebble = 6 if i % 2 == 0 else 3
        py = ground_y + (5 if i % 3 == 0 else 9)
        svg.append(f'<rect x="{px:.1f}" y="{py}" width="{w_pebble}" height="2" fill="{muted}"/>')

    svg.append(
        f'<text x="24" y="28" fill="{ink}" font-family="JetBrains Mono, monospace" font-size="12" font-weight="600">'
        f'EP #{state["episode"]} • {mode_tag}</text>'
        f'<text x="616" y="28" text-anchor="end" fill="{ink}" font-family="JetBrains Mono, monospace" font-size="13">'
        f'HI {int(state["hi_score"]):05d}   {int(env.score):05d}</text>'
    )

    if state["exploring"] and not crashed:
        svg.append(
            f'<rect x="24" y="38" width="142" height="20" rx="4" fill="{accent_blue}"/>'
            f'<text x="32" y="52" fill="#FFFFFF" font-family="JetBrains Mono, monospace" font-size="11" font-weight="600">'
            f'ε-GREEDY: AZAR</text>'
        )

    if -50 < obs_x < 635:
        svg.append(f'<g transform="translate({obs_x:.1f},{obs_top:.1f})" fill="{obs_color}"><path d="{obs_path}"/></g>')

    svg.append(f'<g transform="translate({dino_x},{dino_top:.1f})" fill="{ink}"><path d="{dino_path}"/></g>')

    if state["hitboxes"]:
        svg.append(
            f'<rect x="{dino_x+4}" y="{dino_top+2:.1f}" width="{dw-8}" height="{dh-4}" '
            f'fill="none" stroke="{dino_box_col}" stroke-width="1.5" stroke-dasharray="4,2"/>'
        )
        if 0 < obs_x < 615:
            svg.append(
                f'<rect x="{obs_x+3:.1f}" y="{obs_top+2:.1f}" width="{ow-6}" height="{oh-4}" '
                f'fill="none" stroke="{obs_box_col}" stroke-width="1.5" stroke-dasharray="4,2"/>'
            )

    if state["raycast"] and (dino_x + dw) < obs_x < 615:
        ry = obs_top + oh * 0.5
        dy = dino_top + dh * 0.45
        svg.append(
            f'<line x1="{dino_x + dw}" y1="{dy:.1f}" x2="{obs_x:.1f}" y2="{ry:.1f}" '
            f'stroke="{accent_blue}" stroke-width="1.8" stroke-dasharray="5,3"/>'
            f'<circle cx="{obs_x:.1f}" cy="{ry:.1f}" r="3.5" fill="{accent_blue}"/>'
            f'<text x="{(dino_x + dw + obs_x)/2 - 20:.1f}" y="{min(dy, ry) - 7:.1f}" fill="{accent_blue}" '
            f'font-family="JetBrains Mono, monospace" font-size="11" font-weight="600">Δx={int(env.obs_x)}px</text>'
        )

    if crashed:
        svg.append(
            '<rect x="215" y="95" width="210" height="36" rx="6" fill="#1E40AF"/>'
            '<text x="320" y="118" text-anchor="middle" fill="#FFFFFF" '
            'font-family="JetBrains Mono, monospace" font-size="13" font-weight="600">'
            'COLISIÓN • reward = -10</text>'
        )

    svg.append("</svg>")
    return "".join(svg)


# ==============================================================================
# 4. INTERFAZ WEB NICEGUI EN TEMA GRIS PIZARRA + AZUL
# ==============================================================================
ui.add_head_html("""
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Newsreader:opsz,wght@6..72,600&display=swap" rel="stylesheet">
<script>
window.addEventListener('keydown', function(e) {
    if (['Space', 'ArrowUp', 'ArrowDown'].includes(e.code) && document.activeElement?.tagName !== 'INPUT') {
        e.preventDefault();
    }
}, {passive: false});
</script>
""")


def on_key(e):
    key_name = getattr(e.key, "name", str(e.key))
    is_jump = bool(getattr(e.key, "space", False) or getattr(e.key, "arrow_up", False) or key_name in (" ", "Space", "ArrowUp", "w", "W"))
    is_duck = bool(getattr(e.key, "arrow_down", False) or key_name in ("ArrowDown", "s", "S"))

    if e.action.keydown:
        if is_jump:
            state["jump_buffer"] = 6
        elif is_duck:
            state["duck_held"] = True
    elif e.action.keyup and is_duck:
        state["duck_held"] = False


ui.keyboard(on_key=on_key, ignore=[])

BTN_ACTIVE = "background:#2563EB !important; color:#FFFFFF !important; border:1px solid #1D4ED8; font-weight:600;"
BTN_IDLE = "background:#E2E8F0 !important; color:#1E293B !important; border:1px solid #CBD5E1; font-weight:500;"

page_bg = ui.column().classes("w-full min-h-screen items-center p-6").style("background-color:#E5E7EB;")

with page_bg:
    with ui.column().classes("w-full max-w-5xl gap-4"):
        header_row = ui.row().classes("w-full justify-between items-end pb-3").style("border-bottom: 1px solid #CBD5E1;")
        with header_row:
            with ui.column().classes("gap-0"):
                sub_title = ui.label("INTERACTIVE • PYTORCH + GYMNASIUM").style(
                    "color:#2563EB; font-family:'JetBrains Mono'; font-size:11px; font-weight:600;"
                )
                main_title = ui.label("Agente jugando Dino").style(
                    "font-family:'Newsreader', serif; font-size:28px; color:#0F172A;"
                )

            with ui.row().classes("gap-3 items-center"):
                ui.switch("Hitboxes", value=True, on_change=lambda e: state.update(hitboxes=e.value)).props("color=blue-7")
                ui.switch("Raycast", value=True, on_change=lambda e: state.update(raycast=e.value)).props("color=blue-7")

                def toggle_theme(e):
                    dark = e.value
                    state["dark"] = dark
                    page_bg.style(f"background-color: {'#0B1120' if dark else '#E5E7EB'};")
                    left_card.style(f"background: {'#1E293B' if dark else '#F1F5F9'}; border: 1px solid {'#334155' if dark else '#CBD5E1'};")
                    right_card.style(
                        f"background: {'#1E293B' if dark else '#F1F5F9'}; border: 1px solid {'#334155' if dark else '#CBD5E1'}; "
                        f"color: {'#E2E8F0' if dark else '#1E293B'}; font-family:'JetBrains Mono', monospace;"
                    )
                    main_title.style(f"font-family:'Newsreader', serif; font-size:28px; color: {'#F8FAFC' if dark else '#0F172A'};")
                    sub_title.style(f"color: {'#38BDF8' if dark else '#2563EB'}; font-family:'JetBrains Mono'; font-size:11px; font-weight:600;")
                    header_row.style(f"border-bottom: 1px solid {'#334155' if dark else '#CBD5E1'};")

                ui.switch("Oscuro", value=False, on_change=toggle_theme).props("color=blue-7")

        with ui.row().classes("w-full gap-4 no-wrap items-stretch"):
            left_card = ui.card().classes("w-2/3 p-3 shadow-none").style("background:#F1F5F9; border:1px solid #CBD5E1;")
            with left_card:
                canvas_html = ui.html(render_svg(), sanitize=False).classes("w-full")

                mode_buttons = {}

                def set_agent(mode_name: str, ep: int):
                    global obs
                    state["mode"] = mode_name
                    state["episode"] = ep
                    state["crash_timer"] = 0
                    state["jump_buffer"] = 0
                    state["duck_held"] = False
                    obs, _ = env.reset()
                    for k, b in mode_buttons.items():
                        b.style(BTN_ACTIVE if k == mode_name else BTN_IDLE)
                    manual_bar.set_visibility(mode_name == "manual")
                    ui.run_javascript("document.activeElement?.blur();")

                with ui.row().classes("w-full justify-between items-center mt-2"):
                    with ui.row().classes("gap-2"):
                        mode_buttons["dqn"] = ui.button(
                            "DQN AGENT (Ep. 800)", on_click=lambda: set_agent("dqn", 800)
                        ).props("unelevated no-caps").style(BTN_ACTIVE)

                        mode_buttons["novice"] = ui.button(
                            "Novato ε-greedy (Ep. 15)", on_click=lambda: set_agent("novice", 15)
                        ).props("unelevated no-caps").style(BTN_IDLE)

                        mode_buttons["manual"] = ui.button(
                            "Jugar Manual (Espacio / ↓)", on_click=lambda: set_agent("manual", 1)
                        ).props("unelevated no-caps").style(BTN_IDLE)

                    ui.switch("Modo GIF", on_change=lambda e: setattr(header_row, "visible", not e.value)).props("color=blue-7")

                manual_bar = ui.row().classes("w-full items-center justify-between mt-1 px-3 py-1 rounded").style(
                    "background:#E2E8F0; border:1px solid #CBD5E1; color:#1E293B; font-family:'JetBrains Mono'; font-size:12px;"
                )
                with manual_bar:
                    ui.label("Teclado activo: [Espacio / ↑ / W] = Saltar  •  [↓ / S] = Agachar")
                    with ui.row().classes("gap-2"):
                        ui.button("↑ Saltar", on_click=lambda: state.update(jump_buffer=6)).props("dense outline no-caps color=blue-8")
                        duck_btn = ui.button("↓ Agachar").props("dense outline no-caps color=blue-grey-8")
                        duck_btn.on("mousedown", lambda: state.update(duck_held=True))
                        duck_btn.on("mouseup", lambda: state.update(duck_held=False))
                        duck_btn.on("mouseleave", lambda: state.update(duck_held=False))
                manual_bar.set_visibility(False)

            right_card = ui.card().classes("w-1/3 p-4 shadow-none").style(
                "background:#F1F5F9; border:1px solid #CBD5E1; color:#1E293B; font-family:'JetBrains Mono', monospace;"
            )
            with right_card:
                ui.label("TENSOR DE ESTADO s_t").classes("text-xs font-bold text-slate-500")
                obs_label = ui.markdown("").classes("text-xs leading-relaxed")
                ui.separator()
                panel_title = ui.label("RED DQN • Q(s, a)").classes("text-xs font-bold text-slate-500")
                q_bars = [ui.linear_progress(value=0.5, show_value=False).props("color=blue-7 track-color=blue-grey-2 size=14px") for _ in range(3)]
                q_texts = [ui.label("").classes("text-xs") for _ in range(3)]


def game_tick():
    global obs
    if state["crash_timer"] > 0:
        state["crash_timer"] -= 1
        if state["crash_timer"] == 0:
            state["episode"] += 1
            obs, _ = env.reset()
        canvas_html.set_content(render_svg())
        return

    act, q_vals = compute_agent_action(obs)
    obs, _, terminated, _, _ = env.step(act)
    state["hi_score"] = max(state["hi_score"], env.score)

    if terminated:
        state["crash_timer"] = 15

    canvas_html.set_content(render_svg())
    obs_label.set_content(
        f"```\n"
        f"dino_y   : {obs[0]:+.2f}\n"
        f"dino_vel : {obs[1]:+.2f}\n"
        f"obs_dist : {obs[2]:+.2f}\n"
        f"obs_h    : {obs[3]:+.2f}\n"
        f"obs_alt  : {obs[4]:+.2f}\n"
        f"speed    : {obs[5]:+.2f}\n"
        f"```"
    )

    panel_title.set_text("ENTRADA HUMANA" if state["mode"] == "manual" else "RED DQN • Q(s, a)")
    names = ["0: CORRER", "1: SALTAR", "2: AGACHAR"]
    q_min, q_max = min(q_vals), max(q_vals)
    span = max(1e-4, q_max - q_min)
    tag_suffix = " ◀ TÚ" if state["mode"] == "manual" else (" ◀ ε-AZAR" if state["exploring"] else " ◀ argmax")

    for i in range(3):
        norm = (q_vals[i] - q_min) / span
        q_bars[i].set_value(round(0.08 + 0.92 * norm, 2))
        marker = tag_suffix if i == act else ""
        q_texts[i].set_text(f"{names[i]}: {q_vals[i]:+.2f}{marker}")


ui.timer(0.033, game_tick)
ui.run(title="Chrome Dino RL • Slate & Blue")
