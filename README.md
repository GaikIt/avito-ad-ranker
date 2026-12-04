Сквозной ML-пайплайн и REST-сервис для оценки релевантности и степени совпадения пар объявлений (`base` и `cand`) на основе открытого датасета объявлений Avito (`.parquet`).

1. Ввод данных и разбор JSON-параметров (`src/ingest_to_sqlite.py`):
   - чтение сэмпла (50 000 пар) из `.parquet` через `pandas` и `pyarrow`;
   - парсинг вложенных словарей атрибутов (`base_json_params`, `cand_json_params`), расчёт количества характеристик, числа пересекающихся ключей, точных совпадений значений и коэффициента Жаккара (`params_jaccard`);
   - загрузка очищенной таблицы `raw_pairs` в локальную БД `SQLite`.
2. Feature Engineering на SQL (`sql/build_features.sql`):
   - расчёт относительных ценовых признаков, в том числе через оконную функцию (`AVG(base_price) OVER (PARTITION BY base_subcategory_name)`);
   - флаги совпадения категорий, параметров, географии, разницы в числе фото и длине текстов;
   - формирование прозрачного `proxy`-таргета (`target`) для прототипирования модели скоринга пар (так как в исходном срезе отсутствуют реальные логи кликов/конверсий).
3. Семантические текстовые признаки (`src/text_features.py`):
   - очистка и нормализация символов-двойников (латинских homoglyphs в кириллице) в заголовках и описаниях;
   - извлечение эмбеддингов (`PyTorch` + `transformers`, модель `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`) с mean pooling и расчёт косинусной близости (`title_emb_cosine`, `desc_emb_cosine`) на подвыборке из 5 000 пар.
4. Обучение и валидация моделей (`src/train.py`):
   - стратифицированное разбиение на `train / val / test` (`70% / 15% / 15%`);
   - сравнение бейзлайна (`LogisticRegression` + `StandardScaler` + `OneHotEncoder` в `Pipeline`) и градиентного бустинга (`CatBoostClassifier` с ранней остановкой по `AUC`).
5. Инференс и контейнеризация (`src/api.py`, `Dockerfile`):
   - REST API на `FastAPI` (`GET /health`, `POST /predict`) с валидацией входных схем через `Pydantic`;
   - сборка воспроизводимого Docker-образа на базе `python:3.13-slim`.

Оценка на выборке из 5 000 пар с подключёнными текстовыми эмбеддингами (доля положительного класса — `0.3208`):

| Модель                        | ROC-AUC    | PR-AUC     | F1-score   |
| ----------------------------- | ---------- | ---------- | ---------- |
| Baseline (LogisticRegression) | **0.7430** | **0.5866** | **0.5060** |
| CatBoostClassifier            | **0.9309** | **0.8526** | **0.7663** |

## Запуск проекта
docker build -t avito-ad-ranker:latest .
docker run --rm -p 8000:8000 avito-ad-ranker:latest
