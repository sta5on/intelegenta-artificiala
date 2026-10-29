"""Веб-интерфейс: uv run streamlit run app.py"""

import matplotlib.pyplot as plt
import streamlit as st

from weather import (INPUTS, PRECIPITATION, RULES, SCENARIOS, infer, parse_inputs, plot_inputs,
                     plot_output, plot_surface)

st.set_page_config(page_title="Прогноз осадков", layout="wide")


def load_scenario(values):
    for variable, value in zip(INPUTS, values):
        st.session_state[variable.name] = f"{value:g}"
    calculate()


def calculate():
    raw = {variable.name: st.session_state.get(variable.name, "") for variable in INPUTS}
    values, errors = parse_inputs(raw)
    st.session_state.errors = errors
    st.session_state.result = None if errors else infer(**values)


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


st.title("Нечёткий прогноз вероятности осадков")
st.caption("Система Мамдани: фаззификация → правила ЕСЛИ-ТО (И = min, ИЛИ = max) → агрегация (max) → центроид")

st.subheader("Исходные данные")
st.write("Готовые сценарии:")
for column, (name, values) in zip(st.columns(len(SCENARIOS)), SCENARIOS.items()):
    column.button(name, on_click=load_scenario, args=(values,), width="stretch")

errors = st.session_state.get("errors", {})
with st.form("inputs"):
    for column, variable in zip(st.columns(3), INPUTS):
        column.text_input(f"{variable.title}, {variable.unit}", key=variable.name,
                          placeholder=f"от {variable.low:g} до {variable.high:g}")
        if variable.name in errors:
            column.error(errors[variable.name])
    st.form_submit_button("Рассчитать", type="primary", on_click=calculate)

result = st.session_state.get("result")

if result:
    st.subheader("Результат")
    left, middle, right = st.columns([1, 1, 3])
    left.metric("Вероятность осадков", f"{result.value:.1f} %")
    middle.metric("Категория", PRECIPITATION.label(result.category))
    message = {"low": right.success, "medium": right.warning, "high": right.error}[result.category]
    message(result.forecast())

st.subheader("Функции принадлежности входов")
if result:
    st.caption("Пунктир - введённое значение, числа - степени принадлежности термам")
show(plot_inputs(result))

if result:
    st.subheader("Фаззификация")
    st.table([{"Переменная": f"{v.title} = {result.inputs[v.name]:g} {v.unit}",
               **{f"Терм {i}": f"{v.label(term)}: {degree:.2f}"
                  for i, (term, degree) in enumerate(result.memberships[v.name].items(), 1)}}
              for v in INPUTS])

st.subheader("Правила")
rows = []
for i, rule in enumerate(RULES, 1):
    row = {"№": i, "Правило": rule.text(), "Источник": rule.source}
    if result:
        row["Сила срабатывания"] = round(result.strengths[i - 1], 2)
    rows.append(row)
if result:
    st.caption("Сила 0 - правило не сработало: хотя бы одно его условие не выполняется совсем")
st.dataframe(rows, hide_index=True, width="stretch", height=35 * (len(rows) + 1) + 3,
             column_config={"Сила срабатывания": st.column_config.ProgressColumn(
                 min_value=0, max_value=1, format="%.2f")})

st.subheader("Агрегация и дефаззификация")
if result:
    st.caption("Каждый выходной терм срезан на уровне самого сильного правила, которое его выводит. "
               "Чёрная линия - объединение срезов, красная - их центр тяжести.")
with st.columns([2, 1])[0]:
    show(plot_output(result))

with st.expander("Как вероятность зависит от влажности и давления"):
    temperature = st.slider("Температура, °C", -20, 40, 20)
    show(plot_surface(temperature))
