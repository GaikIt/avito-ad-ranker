import os
import sqlite3
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

DB_PATH = Path("data/processed/avito_pairs.db")
OUT_PATH = Path("data/processed/text_sim_features.parquet")
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
BATCH_SIZE = 128
MAX_LEN = 96
MAX_ROWS: int | None = 5_000  

HOMOGLYPH_MAP = str.maketrans(
    {
        "a": "а",
        "c": "с",
        "e": "е",
        "o": "о",
        "p": "р",
        "x": "х",
        "y": "у",
        "k": "к",
        "m": "м",
        "t": "т",
        "A": "А",
        "C": "С",
        "E": "Е",
        "O": "О",
        "P": "Р",
        "X": "Х",
        "Y": "У",
        "K": "К",
        "M": "М",
        "T": "Т",
    }
)


def clean_text(val: object) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    text = str(val).translate(HOMOGLYPH_MAP)
    return " ".join(text.split())


def encode_texts(
    texts: list[str],
    tokenizer: AutoTokenizer,
    model: AutoModel,
    device: torch.device,
    label: str,
) -> np.ndarray:
    start = time.time()
    vectors: list[np.ndarray] = []
    model.eval()
    total = len(texts)
    with torch.no_grad():
        for idx, i in enumerate(range(0, total, BATCH_SIZE), start=1):
            batch = texts[i : i + BATCH_SIZE]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_LEN,
                return_tensors="pt",
            ).to(device)
            out = model(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
            summed = torch.sum(out.last_hidden_state * mask, dim=1)
            counts = torch.clamp(mask.sum(dim=1), min=1e-9)
            emb = summed / counts
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            vectors.append(emb.cpu().numpy())

            if idx % 10 == 0 or (i + BATCH_SIZE) >= total:
                done = min(i + BATCH_SIZE, total)
                elapsed = time.time() - start
                print(f"[{label}] {done}/{total} ({elapsed:.1f}s)", flush=True)

    return np.vstack(vectors)


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sum(a * b, axis=1)


def main() -> None:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"БД не найдена: {DB_PATH.resolve()}")

    query = """
        SELECT base_item_id, cand_item_id, base_title, cand_title, base_description, cand_description
        FROM raw_pairs
        WHERE base_price > 0 AND cand_price > 0
    """
    if MAX_ROWS is not None:
        query += f" LIMIT {int(MAX_ROWS)}"

    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(query, conn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}, строк для расчёта: {len(df)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device)

    b_titles = [clean_text(t) for t in df["base_title"]]
    c_titles = [clean_text(t) for t in df["cand_title"]]
    b_descs = [clean_text(t)[:400] for t in df["base_description"]]
    c_descs = [clean_text(t)[:400] for t in df["cand_description"]]

    title_sim = cosine_rows(
        encode_texts(b_titles, tokenizer, model, device, "base_title"),
        encode_texts(c_titles, tokenizer, model, device, "cand_title"),
    )
    desc_sim = cosine_rows(
        encode_texts(b_descs, tokenizer, model, device, "base_desc"),
        encode_texts(c_descs, tokenizer, model, device, "cand_desc"),
    )

    out_df = pd.DataFrame(
        {
            "base_item_id": df["base_item_id"],
            "cand_item_id": df["cand_item_id"],
            "title_emb_cosine": np.round(title_sim, 4),
            "desc_emb_cosine": np.round(desc_sim, 4),
        }
    )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(OUT_PATH, index=False)
    print(f"Готово! Сохранено в {OUT_PATH} ({len(out_df)} строк)", flush=True)


if __name__ == "__main__":
    main()