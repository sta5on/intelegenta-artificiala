"""
задача лаб 1 (вариант 14, язык (abc)^n d e^m), но через регулярное выражение

Регулярка описывает язык напрямую:
  (?:abc)*  ноль или больше блоков abc
  d         ровно одна d
  e*        ноль или больше e

re.fullmatch требует, чтобы под шаблон подошло всё слово целиком,
поэтому якоря ^ и $ не нужны.
"""

import re
import sys

PATTERN = re.compile(r"(?:abc)*de*")


def accepts(word):
    return PATTERN.fullmatch(word) is not None


if __name__ == "__main__":
    if len(sys.argv) > 1:
        words = sys.argv[1:]
    else:
        words = [line.rstrip("\n") for line in sys.stdin]

    for word in words:
        verdict = "ПРИНЯТО" if accepts(word) else "ОТВЕРГНУТО"
        print(f"{word or '(пустое слово)'}: {verdict}")
