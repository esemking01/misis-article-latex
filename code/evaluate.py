"""Проверка правил на независимых базах и сравнение с другими методами.

Запуск:  python evaluate.py  (нужны clients.csv и базы test_*.csv от generate_param.py)
Правила и порог T=70 % подобраны на clients.csv и на остальных базах не меняются.
"""
import json
import sys

import jellyfish
import numpy as np
import pandas as pd
import recordlinkage as rl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from matcher import dates_compatible, gender, normalize, ratio, token_sort_ratio

FIELDS = ["Фамилия", "Имя", "Отчество"]
T = 70


def jw(a, b):
    return int(round(100 * jellyfish.jaro_winkler_similarity(a, b)))


class Base:
    def __init__(self, path):
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        self.df, n = df, len(df)
        self.I, self.J = np.triu_indices(n, k=1)
        I, J = self.I, self.J
        ent = df["entity_id"].to_numpy()
        self.same = ent[I] == ent[J]
        self.total = int(self.same.sum())
        self.sim = {}
        g = np.array([gender(s, p) for s, p in zip(df["Фамилия"], df["Отчество"])], dtype=object)
        self.gender_ok = ~((g[I] != None) & (g[J] != None) & (g[I] != g[J]))  # noqa: E711
        d = df["Дата рождения"].to_numpy()
        self.both = (d[I] != "") & (d[J] != "")
        # совместимость дат считаем по уникальным парам значений
        du, di = np.unique(d, return_inverse=True)
        code = di[I].astype(np.int64) * len(du) + di[J]
        uc, inv = np.unique(code, return_inverse=True)
        okc = np.array([dates_compatible(du[c // len(du)], du[c % len(du)]) for c in uc])
        self.date_ok = okc[inv]
        first = df["Фамилия"].map(lambda s: normalize(s)[:1]).to_numpy()
        self.block = first[I] == first[J]

    def field_sims(self, name, prep, f):
        """схожесть по каждому полю для всех пар (через матрицу уникальных значений)"""
        if name in self.sim:
            return self.sim[name]
        out = []
        for col in FIELDS:
            vals = self.df[col].map(prep).to_numpy()
            uniq, idx = np.unique(vals, return_inverse=True)
            m = len(uniq)
            S = np.zeros((m, m), dtype=np.int16)
            for a in range(m):
                for b in range(a, m):
                    S[a, b] = S[b, a] = f(uniq[a], uniq[b])
            out.append(S[idx[self.I], idx[self.J]])
        self.sim[name] = out
        return out

    def lev(self):
        return self.field_sims("lev", normalize, ratio)

    def lev_raw(self):
        return self.field_sims("raw", lambda s: s, token_sort_ratio)

    def jw(self):
        return self.field_sims("jw", normalize, jw)

    def metrics(self, pred):
        tp = int((pred & self.same).sum())
        fp = int((pred & ~self.same).sum())
        fn = self.total - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / self.total
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        return dict(P=round(p, 3), R=round(r, 3), F1=round(f1, 3), fp=fp, fn=fn)


def rule(b, sims, t, use_gender=True, use_date=True):
    m = np.minimum(np.minimum(sims[0], sims[1]), sims[2])
    pred = m > t
    if use_gender:
        pred &= b.gender_ok
    if use_date:
        pred &= b.date_ok
    return pred


def features(b):
    s = b.lev()
    return np.column_stack([s[0] / 100, s[1] / 100, s[2] / 100, b.gender_ok,
                            b.both & b.date_ok, b.both & ~b.date_ok]).astype(np.float32)


def cand(b):
    """пары-кандидаты для обучаемых методов: все три поля схожи хотя бы на 50 %"""
    s = b.lev()
    return np.minimum(np.minimum(s[0], s[1]), s[2]) > 50


def predict(model, b, t):
    c = cand(b)
    pred = np.zeros(len(b.I), dtype=bool)
    pred[c] = model.predict_proba(features(b)[c])[:, 1] > t
    return pred


def fellegi_sunter(b):
    """ECM (EM для модели Феллеги-Сантера) без разметки на бинарных признаках
    согласия полей; обучается на парах-кандидатах той же базы."""
    s = b.lev()
    X = pd.DataFrame({"fam": s[0] > T, "name": s[1] > T, "patr": s[2] > T,
                      "gender": b.gender_ok, "date_agree": b.both & b.date_ok,
                      "date_disagree": b.both & ~b.date_ok}).astype(np.int8)
    ecm = rl.ECMClassifier(binarize=None)
    c = cand(b)
    ecm.fit(X[c])
    pred = np.zeros(len(b.I), dtype=bool)
    pred[c] = ecm.prob(X[c]).to_numpy() > 0.5
    return pred


def best_threshold(b, simsf, **kw):
    best = max(range(50, 100), key=lambda t: b.metrics(rule(b, simsf(), t, **kw))["F1"])
    return best


def main(test_paths):
    A = Base("clients.csv")
    res = {"tuned_on_A": {}}
    t_jw_raw = best_threshold(A, A.jw, use_gender=False, use_date=False)
    t_jw_full = best_threshold(A, A.jw)
    res["tuned_on_A"] = {"jw_raw": t_jw_raw, "jw_full": t_jw_full}
    XA, cA = features(A), cand(A)
    lr = LogisticRegression(max_iter=2000).fit(XA[cA], A.same[cA])
    gb = HistGradientBoostingClassifier(early_stopping=False, max_iter=300,
                                        random_state=0).fit(XA[cA], A.same[cA])
    res["lr_coef"] = [round(float(c), 2) for c in lr.coef_[0]]
    # порог вероятности подбирается по F1 на исходной базе, как и для остальных методов
    grid = np.arange(0.05, 0.96, 0.01)
    t_lr = float(max(grid, key=lambda t: A.metrics(predict(lr, A, t))["F1"]))
    t_gb = float(max(grid, key=lambda t: A.metrics(predict(gb, A, t))["F1"]))
    res["tuned_on_A"].update(lr=round(t_lr, 2), gb=round(t_gb, 2))
    for path in ["clients.csv"] + test_paths:
        b = A if path == "clients.csv" else Base(path)
        lev, raw = b.lev(), b.lev_raw()
        r = {
            "records": len(b.df), "true_pairs": b.total,
            "V0 исходный": b.metrics(rule(b, raw, T, False, False)),
            "V1 нормализация": b.metrics(rule(b, lev, T, False, False)),
            "V2 пол": b.metrics(rule(b, lev, T, True, False)),
            "V3 дата (предложенный)": b.metrics(rule(b, lev, T)),
            "V3 + блокировка": b.metrics(rule(b, lev, T) & b.block),
            "Джаро-Винклер": b.metrics(rule(b, b.jw(), t_jw_raw, False, False)),
            "Джаро-Винклер + пол + дата": b.metrics(rule(b, b.jw(), t_jw_full)),
            "Феллеги-Сантер (EM)": b.metrics(fellegi_sunter(b)),
            "логистическая регрессия": b.metrics(predict(lr, b, t_lr)),
            "градиентный бустинг": b.metrics(predict(gb, b, t_gb)),
        }
        pred = rule(b, lev, T)
        sure, review = pred & b.both, pred & ~b.both
        r["исходы"] = {"sure": int(sure.sum()), "sure_true": int((sure & b.same).sum()),
                       "review": int(review.sum()), "review_true": int((review & b.same).sum())}
        r["block_share"] = round(float(b.block.mean()), 3)
        res[path] = r
        print(path, json.dumps(r, ensure_ascii=False), flush=True)
    json.dump(res, open("results_eval.json", "w"), ensure_ascii=False, indent=1)
    print("tuned:", res["tuned_on_A"], "lr:", res["lr_coef"])


if __name__ == "__main__":
    main(sys.argv[1:])
