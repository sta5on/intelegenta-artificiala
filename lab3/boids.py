"""
Лабораторная работа №3, вариант 1.

Стая птиц в 2D по алгоритму Boids Крейга Рейнольдса. Каждая птица видит
соседей в радиусе взаимодействия и складывает три управляющих вектора:
центрирование, выравнивание и разделение. Поле 100x100 замкнуто в тор:
птица, вылетевшая за край, появляется с противоположной стороны.
"""

import argparse
from dataclasses import dataclass, replace

import numpy as np

N_BIRDS = 50
STEPS = 1000
SEED = 42

# Пороги для статистики. Они не зависят от параметров стаи,
# чтобы эксперименты с разным радиусом можно было сравнивать между собой.
GROUP_DISTANCE = 10.0
COLLISION_DISTANCE = 1.0


@dataclass
class Params:
    size: float = 100.0
    radius: float = 10.0
    separation_radius: float = 3.0
    w_cohesion: float = 0.01
    w_alignment: float = 0.05
    w_separation: float = 0.1
    max_speed: float = 1.0
    # без нижней границы птица может почти остановиться, а у живой птицы так не бывает
    min_speed: float = 0.3
    max_accel: float = 0.1


# Режимы для показа, переключаются клавишами 1-4
PRESETS = {
    "1": ("Заданные веса", Params()),
    "2": ("Плотный комок", Params(w_cohesion=0.05, w_alignment=0.05, w_separation=0.01)),
    "3": ("Рассеивание", Params(w_cohesion=0.0, w_alignment=0.0, w_separation=0.3)),
    "4": ("Малый радиус", Params(radius=3.0)),
}


def limit(vectors, max_length):
    """Укорачивает векторы длиннее max_length, направление не меняется."""
    length = np.linalg.norm(vectors, axis=1, keepdims=True)
    scale = np.minimum(1.0, max_length / np.maximum(length, 1e-12))
    return vectors * scale


def pairwise(pos, size):
    """
    offsets[i, j] - вектор от птицы i к птице j, dist[i, j] - его длина.
    Поле замкнуто, поэтому берётся кратчайший путь, в том числе через край.
    """
    offsets = pos[None, :, :] - pos[:, None, :]
    offsets -= size * np.round(offsets / size)
    dist = np.linalg.norm(offsets, axis=2)
    return offsets, dist


def steering(pos, vel, params):
    """Три управляющих вектора для каждой птицы: (центрирование, выравнивание, разделение)."""
    offsets, dist = pairwise(pos, params.size)
    not_self = ~np.eye(len(pos), dtype=bool)

    neighbors = (dist < params.radius) & not_self
    count = neighbors.sum(axis=1, keepdims=True)
    has_neighbors = count > 0
    count = np.maximum(count, 1)

    # вектор к центру масс соседей = среднее смещение до них
    cohesion = (neighbors[:, :, None] * offsets).sum(axis=1) / count
    mean_vel = (neighbors[:, :, None] * vel[None, :, :]).sum(axis=1) / count
    alignment = np.where(has_neighbors, mean_vel - vel, 0.0)

    # 1/d^2 вдоль смещения: вектор длиной 1/d, чем ближе сосед, тем сильнее толчок
    close = (dist < params.separation_radius) & not_self
    push = offsets / np.maximum(dist, 1e-9)[:, :, None] ** 2
    separation = -(close[:, :, None] * push).sum(axis=1)

    return cohesion, alignment, separation


def step(pos, vel, params):
    cohesion, alignment, separation = steering(pos, vel, params)
    accel = (params.w_cohesion * cohesion
             + params.w_alignment * alignment
             + params.w_separation * separation)
    accel = limit(accel, params.max_accel)

    vel = vel + accel
    speed = np.linalg.norm(vel, axis=1, keepdims=True)
    vel = vel / np.maximum(speed, 1e-12) * np.clip(speed, params.min_speed, params.max_speed)
    pos = (pos + vel) % params.size
    return pos, vel


class Flock:
    def __init__(self, n_birds=N_BIRDS, params=None, seed=SEED):
        self.n_birds = n_birds
        self.params = params or Params()
        self.reset(seed)

    def reset(self, seed):
        self.seed = seed
        rng = np.random.default_rng(seed)
        p = self.params
        self.pos = rng.uniform(0, p.size, (self.n_birds, 2))
        angle = rng.uniform(0, 2 * np.pi, self.n_birds)
        speed = rng.uniform(p.min_speed, p.max_speed, self.n_birds)
        self.vel = np.column_stack([np.cos(angle), np.sin(angle)]) * speed[:, None]
        self.steps = 0

    def step(self):
        self.pos, self.vel = step(self.pos, self.vel, self.params)
        self.steps += 1

    def stats(self):
        return flock_stats(self.pos, self.vel, self.params.size)


def group_sizes(pos, size, distance=GROUP_DISTANCE):
    """Размеры групп по убыванию. Птицы в одной группе, если их связывает цепочка соседей ближе distance."""
    _, dist = pairwise(pos, size)
    linked = dist < distance
    unseen = set(range(len(pos)))
    sizes = []
    while unseen:
        stack = [unseen.pop()]
        members = 1
        while stack:
            i = stack.pop()
            for j in np.flatnonzero(linked[i]):
                j = int(j)
                if j in unseen:
                    unseen.remove(j)
                    stack.append(j)
                    members += 1
        sizes.append(members)
    return sorted(sizes, reverse=True)


def polarization(vel):
    """Длина среднего направления полёта: 1 - все летят в одну сторону, около 0 - кто куда."""
    directions = vel / np.linalg.norm(vel, axis=1, keepdims=True)
    return float(np.linalg.norm(directions.mean(axis=0)))


def flock_stats(pos, vel, size):
    _, dist = pairwise(pos, size)
    upper = dist[np.triu_indices(len(pos), k=1)]
    sizes = group_sizes(pos, size)
    return {
        "groups": len(sizes),
        "largest": sizes[0],
        "polarization": polarization(vel),
        "min_distance": float(upper.min()),
        "collisions": int((upper < COLLISION_DISTANCE).sum()),
    }


def run(params, n_birds=N_BIRDS, steps=STEPS, seed=SEED, tail=200):
    """Прогон без окна. Статистика усредняется по последним tail шагам, когда стая уже сложилась."""
    flock = Flock(n_birds, params, seed)
    history = []
    for _ in range(steps):
        flock.step()
        if flock.steps > steps - tail:
            history.append(flock.stats())
    return {
        "groups": np.mean([s["groups"] for s in history]),
        "largest": np.mean([s["largest"] for s in history]),
        "polarization": np.mean([s["polarization"] for s in history]),
        "min_distance": min(s["min_distance"] for s in history),
        "collisions": np.mean([s["collisions"] for s in history]),
    }


EXPERIMENTS = [
    ("Радиус 3", Params(radius=3.0)),
    ("Радиус 5", Params(radius=5.0)),
    ("Радиус 10 (база)", Params()),
    ("Радиус 20", Params(radius=20.0)),
    ("Радиус 40", Params(radius=40.0)),
    ("Без центрирования", Params(w_cohesion=0.0)),
    ("Без выравнивания", Params(w_alignment=0.0)),
    ("Без разделения", Params(w_separation=0.0)),
    ("Центрирование 0.05", Params(w_cohesion=0.05)),
    ("Разделение 0.5", Params(w_separation=0.5)),
    ("Только разделение", Params(w_cohesion=0.0, w_alignment=0.0)),
    ("Плотный комок", PRESETS["2"][1]),
    ("Рассеивание", PRESETS["3"][1]),
]


def print_experiments(n_birds, steps, seeds):
    print(f"Птиц: {n_birds}, шагов: {steps}, запусков на строку: {seeds} (seed от 0 до {seeds - 1})")
    print(f"Статистика по последним 200 шагам; группа - птицы, связанные цепочкой ближе {GROUP_DISTANCE:g}")
    print()
    header = f"{'Эксперимент':22}{'R':>5}{'w_c':>6}{'w_a':>6}{'w_s':>6}" \
             f"{'Групп':>8}{'Крупн.':>8}{'Согл.':>7}{'Мин.d':>7}{'Пар<1':>7}"
    print(header)
    print("-" * len(header))
    for name, params in EXPERIMENTS:
        results = [run(params, n_birds, steps, seed) for seed in range(seeds)]
        avg = {key: np.mean([r[key] for r in results]) for key in results[0]}
        print(f"{name:22}{params.radius:>5g}{params.w_cohesion:>6g}{params.w_alignment:>6g}"
              f"{params.w_separation:>6g}{avg['groups']:>8.1f}{avg['largest']:>8.1f}"
              f"{avg['polarization']:>7.2f}{avg['min_distance']:>7.2f}{avg['collisions']:>7.2f}")


def print_run(flock, steps, every=100):
    print(f"Птиц: {flock.n_birds}, seed={flock.seed}, {flock.params}")
    print()
    print(f"{'Шаг':>6}{'Групп':>8}{'Крупнейшая':>12}{'Согласованность':>17}{'Мин. расстояние':>17}")

    def line():
        s = flock.stats()
        print(f"{flock.steps:>6}{s['groups']:>8}{s['largest']:>12}"
              f"{s['polarization']:>17.2f}{s['min_distance']:>17.2f}")

    line()
    for _ in range(steps):
        flock.step()
        if flock.steps % every == 0:
            line()


def status_text(flock, preset_name):
    s = flock.stats()
    return (f"{preset_name}  |  шаг {flock.steps}  |  групп {s['groups']}, крупнейшая {s['largest']}  |  "
            f"согласованность {s['polarization']:.2f}  |  мин. расстояние {s['min_distance']:.2f}")


def draw_birds(ax, flock):
    directions = flock.vel / np.linalg.norm(flock.vel, axis=1, keepdims=True)
    return ax.quiver(flock.pos[:, 0], flock.pos[:, 1], directions[:, 0], directions[:, 1],
                     angles="xy", scale_units="xy", scale=0.4, pivot="middle",
                     width=0.006, color="tab:blue")


def setup_field(ax, size):
    ax.set_xlim(0, size)
    ax.set_ylim(0, size)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


class App:
    """Окно с анимацией, ползунками параметров, кнопками и пресетами на клавишах 1-4."""

    SLIDERS = [
        # (поле Params, подпись, минимум, максимум)
        ("radius", "Радиус", 1.0, 50.0),
        ("w_cohesion", "Центрирование", 0.0, 0.1),
        ("w_alignment", "Выравнивание", 0.0, 0.3),
        ("w_separation", "Разделение", 0.0, 1.0),
        ("max_speed", "Макс. скорость", 0.3, 3.0),
    ]

    def __init__(self, flock):
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation
        from matplotlib.widgets import Button, Slider

        self.flock = flock
        self.paused = False
        self.preset_name = "Свои параметры"

        self.fig = plt.figure(figsize=(9, 10.5))
        self.fig.canvas.manager.set_window_title("Boids: стая птиц")
        self.ax = self.fig.add_axes((0.05, 0.32, 0.9, 0.62))
        setup_field(self.ax, flock.params.size)
        self.title = self.ax.set_title("", fontsize=9)
        self.birds = draw_birds(self.ax, flock)

        self.sliders = {}
        for row, (name, label, low, high) in enumerate(self.SLIDERS):
            slider_ax = self.fig.add_axes((0.25, 0.25 - row * 0.04, 0.6, 0.025))
            slider = Slider(slider_ax, label, low, high, valinit=getattr(flock.params, name))
            slider.on_changed(lambda value, name=name: self.set_param(name, value))
            self.sliders[name] = slider

        self.buttons = []
        for col, (label, action) in enumerate([("Пауза", self.toggle_pause),
                                                ("Заново", self.restart),
                                                ("Перемешать", self.shuffle)]):
            button = Button(self.fig.add_axes((0.25 + col * 0.21, 0.025, 0.18, 0.04)), label)
            button.on_clicked(lambda event, action=action: action())
            self.buttons.append(button)

        keys = ",  ".join(f"{key} - {name}" for key, (name, _) in PRESETS.items())
        self.fig.text(0.5, 0.965, f"Клавиши: {keys},  пробел - пауза", ha="center", fontsize=9)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

        self.animation = FuncAnimation(self.fig, self.update, interval=30, cache_frame_data=False)
        self.redraw()

    def set_param(self, name, value):
        setattr(self.flock.params, name, float(value))
        self.preset_name = "Свои параметры"

    def apply_preset(self, key):
        name, preset = PRESETS[key]
        for field_name in self.sliders:
            self.sliders[field_name].set_val(getattr(preset, field_name))
        self.flock.params = replace(preset)
        self.preset_name = name
        self.redraw()

    def toggle_pause(self):
        self.paused = not self.paused

    def restart(self):
        self.flock.reset(self.flock.seed)
        self.redraw()

    def shuffle(self):
        self.flock.reset(self.flock.seed + 1)
        self.redraw()

    def on_key(self, event):
        if event.key in PRESETS:
            self.apply_preset(event.key)
        elif event.key == " ":
            self.toggle_pause()

    def update(self, _frame):
        if not self.paused:
            self.flock.step()
        self.redraw()
        return self.birds, self.title

    def redraw(self):
        directions = self.flock.vel / np.linalg.norm(self.flock.vel, axis=1, keepdims=True)
        self.birds.set_offsets(self.flock.pos)
        self.birds.set_UVC(directions[:, 0], directions[:, 1])
        self.title.set_text(status_text(self.flock, self.preset_name))
        self.fig.canvas.draw_idle()


def save_gif(flock, path, steps, every=2):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    fig, ax = plt.subplots(figsize=(5, 5.3))
    setup_field(ax, flock.params.size)
    title = ax.set_title("", fontsize=8)
    birds = draw_birds(ax, flock)

    def update(_frame):
        for _ in range(every):
            flock.step()
        directions = flock.vel / np.linalg.norm(flock.vel, axis=1, keepdims=True)
        birds.set_offsets(flock.pos)
        birds.set_UVC(directions[:, 0], directions[:, 1])
        s = flock.stats()
        title.set_text(f"шаг {flock.steps}: групп {s['groups']}, согласованность {s['polarization']:.2f}")
        return birds, title

    animation = FuncAnimation(fig, update, frames=steps // every, blit=False)
    animation.save(path, writer=PillowWriter(fps=25), dpi=70)
    plt.close(fig)


def save_snapshots(path, n_birds, seed, moments=(0, 100, 300, 1000)):
    """Кадры каждого пресета в несколько моментов времени: строка - пресет, столбец - шаг."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(PRESETS), len(moments), figsize=(3 * len(moments), 3.1 * len(PRESETS)))
    for row, (name, preset) in enumerate(PRESETS.values()):
        flock = Flock(n_birds, replace(preset), seed)
        for col, moment in enumerate(moments):
            while flock.steps < moment:
                flock.step()
            ax = axes[row, col]
            setup_field(ax, preset.size)
            draw_birds(ax, flock)
            s = flock.stats()
            ax.set_title(f"шаг {moment}: групп {s['groups']}, согл. {s['polarization']:.2f}", fontsize=9)
            if col == 0:
                ax.set_ylabel(name, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main(argv=None):
    defaults = Params()
    parser = argparse.ArgumentParser(description="Boids: моделирование стаи птиц")
    parser.add_argument("--birds", type=int, default=N_BIRDS)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--size", type=float, default=defaults.size, help="сторона квадратного поля")
    parser.add_argument("--radius", type=float, default=defaults.radius, help="радиус взаимодействия")
    parser.add_argument("--separation-radius", type=float, default=defaults.separation_radius)
    parser.add_argument("--cohesion", type=float, default=defaults.w_cohesion, help="вес центрирования")
    parser.add_argument("--alignment", type=float, default=defaults.w_alignment, help="вес выравнивания")
    parser.add_argument("--separation", type=float, default=defaults.w_separation, help="вес разделения")
    parser.add_argument("--max-speed", type=float, default=defaults.max_speed)
    parser.add_argument("--min-speed", type=float, default=defaults.min_speed)
    parser.add_argument("--max-accel", type=float, default=defaults.max_accel)
    parser.add_argument("--headless", action="store_true", help="без окна, печатать статистику каждые 100 шагов")
    parser.add_argument("--experiments", action="store_true", help="прогнать таблицу экспериментов")
    parser.add_argument("--seeds", type=int, default=5, help="запусков на строку в --experiments")
    parser.add_argument("--save-gif", metavar="FILE", help="записать анимацию в GIF")
    parser.add_argument("--save-snapshots", metavar="FILE", help="сохранить кадры всех пресетов в PNG")
    args = parser.parse_args(argv)

    params = Params(size=args.size, radius=args.radius, separation_radius=args.separation_radius,
                    w_cohesion=args.cohesion, w_alignment=args.alignment, w_separation=args.separation,
                    max_speed=args.max_speed, min_speed=args.min_speed, max_accel=args.max_accel)
    flock = Flock(args.birds, params, args.seed)

    if args.experiments:
        print_experiments(args.birds, args.steps, args.seeds)
    elif args.headless:
        print_run(flock, args.steps)
    elif args.save_gif:
        save_gif(flock, args.save_gif, args.steps)
    elif args.save_snapshots:
        save_snapshots(args.save_snapshots, args.birds, args.seed)
    else:
        import matplotlib.pyplot as plt
        app = App(flock)  # noqa: F841 - без ссылки анимацию соберёт сборщик мусора
        plt.show()


if __name__ == "__main__":
    main()
