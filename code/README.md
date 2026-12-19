# Поиск нечётких дубликатов клиентов: эксперименты

Код к статье «Петров и Петрова — один человек?».

| Файл | Что делает |
| --- | --- |
| `names.py` | справочники фамилий, имён и отчеств |
| `generate.py` | генерирует тестовую базу `clients.csv` с дубликатами, опечатками и родственниками |
| `matcher.py` | схожесть строк (как `fuzz.ratio` / `token_sort_ratio`), нормализация, пол, даты |
| `experiment.py` | считает точность, полноту и F1 для всех вариантов и порогов, пишет `results.json` |
| `timing.py` | замеряет время полного перебора и перебора с блокировкой |
| `plots.py` | рисует графики по `results.json` |
| `generate_param.py` | тот же генератор, но seed, доля пустых дат, число ошибок и опечатки в первой букве задаются через переменные окружения; без них дает тот же `clients.csv` |
| `extra.py` | классификаторы только на схожести трех полей и телефон как дополнительный признак, пишет `results_extra.json` |
| `evaluate.py` | проверка правил на независимых базах и сравнение с Джаро-Винклером, моделью Феллеги-Сантера, логистической регрессией и градиентным бустингом, пишет `results_eval.json` |

Запуск:

```
pip install pandas numpy matplotlib
python generate.py
python experiment.py
python timing.py
python plots.py
```

Генератор использует фиксированный seed (2026), поэтому цифры воспроизводятся.
Время в `timing.py` зависит от компьютера.

Проверка на независимых базах (нужны еще `jellyfish recordlinkage scikit-learn`):

```
pip install jellyfish recordlinkage scikit-learn
for s in 1 2 3 4 5; do SEED=$s OUT=test_s$s.csv python generate_param.py; done
for s in 11 12 13 14 15; do SEED=$s MISSING_DATE=0.3 ERRS=1,2,2,3 FIRST=1 OUT=test_hard$s.csv python generate_param.py; done
python evaluate.py test_s?.csv test_hard1?.csv
```

Правила и порог 70 % подобраны на `clients.csv`, на остальных базах они не меняются.
Пороги для Джаро-Винклера, логистической регрессии и бустинга подбираются по F1 тоже на `clients.csv`.

Дополнительно (классификаторы только на схожести полей и телефон как признак), после тех же баз:

```
python extra.py test_s?.csv test_hard1?.csv
```

Результат пишется в `results_extra.json`.

Коэффициент Жаккара и Soundex на исходной базе (нужен `jellyfish`):

```
python baselines_extra.py
```

Результат пишется в `results_baselines.json`.
