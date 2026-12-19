"""Коэффициент Жаккара и Soundex на исходной базе (clients.csv).

Жаккар: доля общих символов нормализованных полей, критерий — минимум по трем
полям выше порога; порог подбирается по F1 на этой же базе (лучший случай для меры).
Soundex: поля транслитерируются в латиницу, пара считается дубликатом, если коды
Soundex совпадают во всех трех полях.
Запуск:  python baselines_extra.py   -> results_baselines.json
"""
import json

import jellyfish
import numpy as np

from evaluate import Base, FIELDS
from matcher import normalize

TR = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
              ["a", "b", "v", "g", "d", "e", "e", "zh", "z", "i", "y", "k", "l", "m", "n", "o", "p",
               "r", "s", "t", "u", "f", "kh", "ts", "ch", "sh", "shch", "", "y", "", "e", "yu", "ya"]))


def translit(s):
    return "".join(TR.get(c, c) for c in normalize(s))


def jaccard(a, b):
    A, B = set(a), set(b)
    if not A and not B:
        return 100
    return int(round(100 * len(A & B) / len(A | B)))


def main():
    b = Base("clients.csv")
    sims = b.field_sims("jac", normalize, jaccard)
    mins = np.minimum(np.minimum(sims[0], sims[1]), sims[2])
    best = max(range(30, 100), key=lambda t: b.metrics(mins > t)["F1"])
    res = {"jaccard_best_T": best, "jaccard": b.metrics(mins > best)}
    codes = []
    for col in FIELDS:
        c = b.df[col].map(lambda s: jellyfish.soundex(translit(s)) if translit(s) else "").to_numpy()
        codes.append(c[b.I] == c[b.J])
    res["soundex"] = b.metrics(codes[0] & codes[1] & codes[2])
    # отдельно: какая доля пар с опечаткой в первой букве фамилии теряется
    first = b.df["Фамилия"].map(lambda s: normalize(s)[:1]).to_numpy()
    diff_first = b.same & (first[b.I] != first[b.J])
    res["true_pairs_first_letter_differs"] = int(diff_first.sum())
    json.dump(res, open("results_baselines.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
