"""Веб-интерфейс: uv run streamlit run app.py"""

import matplotlib.pyplot as plt
import streamlit as st

from ga import (EXPERIMENTS, FUNCTION_TEXT, L, OPTIMAL_CHROMOSOMES, OPTIMUM, Params, evolution_rows,
                format_generation, plot_comparison, plot_fitness, plot_function, run, series,
                statistics_rows)

st.set_page_config(page_title="Генетический алгоритм", layout="wide")

DEFAULTS = Params()
for name in ("pc", "pm", "n", "g", "seed"):
    st.session_state.setdefault(name, getattr(DEFAULTS, name))


def load_experiment(params):
    for name in ("pc", "pm", "n", "g", "seed"):
        st.session_state[name] = getattr(params, name)


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


st.title("Генетический алгоритм: поиск максимума функции")
st.caption(f"Вариант 8: {FUNCTION_TEXT}, x ∈ [0, 1]. Хромосома из L = {L} бит, x = b / (2^L − 1) = b / 15.")

with st.expander("Какие операторы применяются и почему", expanded=False):
    st.markdown(
        "- **Инициализация** — случайные 4-битные хромосомы: алгоритм ничего не знает о функции, "
        "поэтому начинает с разных точек пространства поиска.\n"
        "- **Селекция — рулетка.** Вероятность стать родителем равна fitness / сумма fitness. "
        "Лучшие особи чаще передают гены, но и слабые сохраняют шанс, что поддерживает разнообразие.\n"
        "- **Кроссовер — одноточечный, с вероятностью pc.** Точка от 1 до 3, хвосты родителей меняются местами: "
        "потомок комбинирует удачные участки двух хромосом.\n"
        "- **Мутация — побитовая, с вероятностью pm.** Каждый бит потомка независимо инвертируется. "
        "Мутация вносит гены, которых нет в популяции, и вытаскивает её из застоя.\n"
        "- **Замена поколения** — потомки полностью заменяют родителей, без элитизма, "
        "чтобы влияние pc и pm было видно в чистом виде. Лучшая особь за запуск запоминается отдельно.")

st.subheader("Параметры")
st.write("Готовые эксперименты:")
for column, (name, params) in zip(st.columns(len(EXPERIMENTS)), EXPERIMENTS.items()):
    column.button(f"{name}\n\nN={params.n}, pc={params.pc:g}, pm={params.pm:g}", on_click=load_experiment,
                  args=(params,), width="stretch")

columns = st.columns(6)
columns[0].slider("pc — вероятность кроссовера", 0.0, 1.0, step=0.01, key="pc")
columns[1].slider("pm — вероятность мутации", 0.0, 1.0, step=0.01, key="pm")
columns[2].slider("N — размер популяции", 2, 20, key="n")
columns[3].number_input("G — число поколений", min_value=30, max_value=500, step=1, key="g")
columns[4].number_input("seed", min_value=0, step=1, key="seed",
                        help="Одинаковый seed — одинаковый результат при тех же параметрах")
columns[5].text_input("L — длина хромосомы", value=str(L), disabled=True, help="Фиксирована заданием")

params = Params(st.session_state.pc, st.session_state.pm, st.session_state.n, st.session_state.g,
                st.session_state.seed)
result = run(params)
best, where = result.best

st.subheader("Результат")
cols = st.columns(4)
cols[0].metric("Лучшая хромосома", best.bits, f"десятичное {best.code}", delta_color="off")
cols[1].metric("x*", f"{best.x:.4f}")
cols[2].metric("f(x*)", f"{best.fitness:.4f}")
cols[3].metric("Впервые в поколении", where)
if result.found_optimum:
    st.success(f"Найден глобальный максимум, доступный при L = 4: f = {OPTIMUM:.4f} "
               f"(хромосомы {' и '.join(OPTIMAL_CHROMOSOMES)}). Точку x = 0.5 четырьмя битами закодировать нельзя.")
else:
    st.warning(f"Глобальный максимум {OPTIMUM:.4f} не найден: популяция застряла на {best.bits}. "
               "Попробуйте увеличить pm или N.")

left, right = st.columns(2)
with left:
    show(plot_fitness(result))
with right:
    show(plot_function(result))

st.subheader("Таблица статистики поколений")
st.dataframe(statistics_rows(result), hide_index=True, height=300)

st.subheader("Таблица эволюции популяции")
st.dataframe(evolution_rows(result), hide_index=True, height=300)

st.subheader("Лог по поколениям")
for generation in result.generations:
    with st.expander(f"Поколение {generation.number}: max {generation.max:.4f}, "
                     f"среднее {generation.mean:.4f}, min {generation.min:.4f}"):
        st.code(format_generation(generation, params), language=None)

st.subheader("Сравнение экспериментов")
st.caption("Все эксперименты с одним seed: у них одинаковая начальная популяция (при N = 12 первые 4 особи те же). "
           "Одиночный запуск сильно зависит от случая, поэтому ниже есть и статистика по 200 запускам.")
results = {name: run(Params(p.pc, p.pm, p.n, p.g, params.seed)) for name, p in EXPERIMENTS.items()}
chart, _ = st.columns([3, 2])
with chart:
    show(plot_comparison(results))

rows = []
for name, experiment in results.items():
    experiment_best, experiment_where = experiment.best
    stats = series(experiment.params)
    rows.append({
        "Эксперимент": name, "N": experiment.params.n, "pc": experiment.params.pc, "pm": experiment.params.pm,
        "Лучшая хромосома": experiment_best.bits, "x*": round(experiment_best.x, 4),
        "f(x*)": round(experiment_best.fitness, 4), "Поколение": experiment_where,
        "Средний fitness в конце": round(experiment.generations[-1].mean, 4),
        "200 запусков: максимум найден": f"{stats['found_share']:.0%}",
        "200 запусков: среднее поколение находки": round(stats["mean_first_hit"], 1),
        "200 запусков: максимум удерживается": f"{stats['hold_share']:.0%}",
        "200 запусков: средний fitness в конце": round(stats["final_mean"], 4),
    })
st.dataframe(rows, hide_index=True)
