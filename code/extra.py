"""Дополнительные эксперименты к evaluate.py:
1) классификаторы только на схожести трех полей (без правил про пол и даты),
2) телефон как дополнительный признак.

Запуск:  python extra.py test_s1.csv ... test_hard.csv   -> results_extra.json
"""
import json
import re
import sys
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from evaluate import T, Base, cand, features, rule

warnings.filterwarnings("ignore")
GRID = np.arange(0.05, 0.96, 0.01)


def phones(b):
    """phone_eq: оба телефона заполнены и совпадают; phone_diff: оба заполнены и различаются"""
    p = b.df["Телефон"].map(lambda s: re.sub(r"\D", "", s)).to_numpy()
    both = (p[b.I] != "") & (p[b.J] != "")
    eq = both & (p[b.I] == p[b.J])
    return eq, both & ~eq


def sim_features(b):
    s = b.lev()
    return np.column_stack([s[0] / 100, s[1] / 100, s[2] / 100]).astype(np.float32)


def phone_features(b):
    eq, diff = phones(b)
    return np.column_stack([features(b), eq, diff]).astype(np.float32)


def fit(model, A, feat):
    c = cand(A)
    model.fit(feat(A)[c], A.same[c])

    def predict(b, t):
        cb = cand(b)
        pred = np.zeros(len(b.I), dtype=bool)
        pred[cb] = model.predict_proba(feat(b)[cb])[:, 1] > t
        return pred

    t = float(max(GRID, key=lambda t: A.metrics(predict(A, t))["F1"]))
    return predict, t


def main(paths):
    A = Base("clients.csv")
    gb = lambda: HistGradientBoostingClassifier(early_stopping=False, max_iter=300, random_state=0)  # noqa: E731
    models = {
        "лог. регрессия, только схожесть": fit(LogisticRegression(max_iter=2000), A, sim_features),
        "бустинг, только схожесть": fit(gb(), A, sim_features),
        "бустинг + телефон": fit(gb(), A, phone_features),
    }
    out = {"thresholds": {k: round(v[1], 2) for k, v in models.items()}}
    for path in ["clients.csv"] + paths:
        b = A if path == "clients.csv" else Base(path)
        lev = b.lev()
        v3 = rule(b, lev, T)
        eq, diff = phones(b)
        mins = np.minimum(np.minimum(lev[0], lev[1]), lev[2])
        # телефон как подтверждение: совпавший номер спасает пару с более слабой схожестью ФИО
        v4 = v3 | (eq & (mins > 50) & b.gender_ok & b.date_ok)
        r = {k: b.metrics(pred(b, t)) for k, (pred, t) in models.items()}
        r["V3 (предложенный)"] = b.metrics(v3)
        r["V3 + телефон"] = b.metrics(v4)
        r["V3, разный телефон запрещает"] = b.metrics(v3 & ~diff)
        for name, pred in [("V3", v3), ("V4", v4)]:
            sure_old = pred & b.both
            sure = pred & (b.both | eq)
            review = pred & ~(b.both | eq)
            r[f"исходы {name}"] = {"sure_dates_only": int(sure_old.sum()),
                                  "sure": int(sure.sum()), "sure_true": int((sure & b.same).sum()),
                                  "review": int(review.sum()), "review_true": int((review & b.same).sum())}
        out[path] = r
        print(path, json.dumps(r, ensure_ascii=False), flush=True)
    json.dump(out, open("results_extra.json", "w"), ensure_ascii=False, indent=1)
    print(out["thresholds"])


if __name__ == "__main__":
    main(sys.argv[1:])
