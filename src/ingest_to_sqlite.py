import json
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

RAW_DATA_PATH = Path("data/raw/test_part_0001.snappy.parquet")  # проверьте точное имя файла в data/raw
DB_PATH = Path("data/processed/avito_pairs.db")
TABLE_NAME = "raw_pairs"
SAMPLE_ROWS: int | None = 50_000


def parse_json_params(raw_val: Any) -> dict[str, Any]:
    if raw_val is None or (isinstance(raw_val, float) and pd.isna(raw_val)):
        return {}
    if isinstance(raw_val, dict):
        return raw_val
    if isinstance(raw_val, str):
        try:
            parsed = json.loads(raw_val)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def extract_json_features(row: pd.Series) -> pd.Series:
    base_params = parse_json_params(row.get("base_json_params"))
    cand_params = parse_json_params(row.get("cand_json_params"))

    base_keys = set(base_params.keys())
    cand_keys = set(cand_params.keys())
    common_keys = base_keys & cand_keys

    exact_matches = sum(
        1
        for k in common_keys
        if json.dumps(base_params[k], sort_keys=True, ensure_ascii=False)
        == json.dumps(cand_params[k], sort_keys=True, ensure_ascii=False)
    )

    union_len = len(base_keys | cand_keys)
    jaccard = len(common_keys) / union_len if union_len > 0 else 0.0

    return pd.Series(
        {
            "base_params_count": len(base_keys),
            "cand_params_count": len(cand_keys),
            "common_params_keys_count": len(common_keys),
            "exact_params_matches_count": exact_matches,
            "params_jaccard": jaccard,
        }
    )


def main() -> None:
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Файл не найден: {RAW_DATA_PATH.resolve()}")

    df = pd.read_parquet(RAW_DATA_PATH)
    if SAMPLE_ROWS is not None and len(df) > SAMPLE_ROWS:
        df = df.sample(n=SAMPLE_ROWS, random_state=42).reset_index(drop=True)

    json_feats = df.apply(extract_json_features, axis=1)
    df = pd.concat([df, json_feats], axis=1)

    cols_to_drop = [
        c for c in ["base_json_params", "cand_json_params", "__index_level_0__"] if c in df.columns
    ]
    df = df.drop(columns=cols_to_drop)

    for flag in ["is_same_location", "is_same_region"]:
        if flag in df.columns:
            df[flag] = df[flag].fillna(False).astype(int)

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql(TABLE_NAME, conn, if_exists="replace", index=False)

    print(f"OK: {len(df)} строк, {len(df.columns)} колонок сохранено в {DB_PATH}")


if __name__ == "__main__":
    main()