"""
Preprocess NELA-PS full corpus for Colab upload.

Reads the 11 GB CSV in chunks, assigns topics using keyword rules (+ LDA for
any residual), then writes a slim CSV containing only the columns needed for
graph construction and the stochastic model:

    date, source, topic, network, location, ip2024

Content and title are dropped immediately after topic assignment so peak RAM
stays well under 2 GB regardless of corpus size.

Output: data/nela_ps_slim.csv  (~50-200 MB depending on corpus size)
Upload this file to Google Drive instead of the raw 11 GB CSV, then set
DATA_PATH in the Colab notebook to point to it.
"""

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import TfidfVectorizer

DATA_PATH   = Path("data/nela_ps_newsdata.csv")
OUTPUT_PATH = Path("data/nela_ps_slim.csv")
CHUNK_SIZE  = 20_000   # rows per chunk — raise to 50_000 if you have >8 GB RAM
N_LDA_TOPICS = 10

KEYWORD_RULES = [
    ("sports_rankings",    ["rank", "bracket", "tennis", "golf", "swim", "track",
                            "soccer", "basketball", "football", "baseball", "volleyball"]),
    ("campaign_finance",   ["donat", "campaign", "committee", "pac ", "fund", "election",
                            "contribut"]),
    ("salary_compensation",["earn", "salary", "compensat", "paid", "wage", "school",
                            "university", "college", "district"]),
    ("real_estate",        ["sold", "sale", "property", "home", "house", "mortgage",
                            "foreclosure", "deed", "parcel"]),
    ("government_records", ["contract", "permit", "license", "bid", "procurement",
                            "government", "municipal", "county", "city council"]),
    ("business_finance",   ["revenue", "profit", "loss", "quarter", "earnings",
                            "stock", "market", "invest", "fiscal"]),
    ("crime_courts",       ["arrest", "charge", "court", "sentence", "guilty",
                            "verdict", "lawsuit", "indict"]),
    ("health_public",      ["health", "hospital", "covid", "vaccin", "clinic",
                            "medical", "patient", "care"]),
]

KEEP_COLS   = ["date", "source", "network", "location", "ip2024"]
TEXT_COLS   = ["title", "content"]
OUTPUT_COLS = KEEP_COLS + ["topic"]


def assign_keyword_topic(text: str):
    for topic, keywords in KEYWORD_RULES:
        if any(kw in text for kw in keywords):
            return topic
    return None


def fit_lda(texts: list[str]) -> list[str]:
    print(f"    Fitting LDA on {len(texts):,} unmatched articles …", flush=True)
    vectorizer = TfidfVectorizer(max_features=500, stop_words="english",
                                 min_df=2, max_df=0.9)
    X = vectorizer.fit_transform(texts)
    lda = LatentDirichletAllocation(n_components=N_LDA_TOPICS,
                                    random_state=42, max_iter=20)
    lda.fit(X)
    doc_topics = lda.transform(X).argmax(axis=1)
    labels = [f"lda_topic_{i}" for i in doc_topics]
    terms = vectorizer.get_feature_names_out()
    print("    LDA top-words per topic:")
    for idx, comp in enumerate(lda.components_):
        top = ", ".join(terms[i] for i in comp.argsort()[-8:][::-1])
        print(f"      lda_topic_{idx}: {top}")
    return labels


def main():
    if not DATA_PATH.exists():
        sys.exit(f"ERROR: {DATA_PATH} not found. Run from the project root.")

    # discover which columns actually exist in this CSV
    available = pd.read_csv(DATA_PATH, nrows=0).columns.tolist()
    load_cols = [c for c in KEEP_COLS + TEXT_COLS if c in available]
    missing = [c for c in KEEP_COLS if c not in available]
    if missing:
        print(f"WARNING: columns not found and will be skipped: {missing}")

    print(f"Input:  {DATA_PATH}  ({DATA_PATH.stat().st_size / 1e9:.1f} GB)")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Chunk size: {CHUNK_SIZE:,} rows\n")

    matched_chunks: list[pd.DataFrame] = []
    unmatched_meta: list[pd.DataFrame] = []
    unmatched_texts: list[str] = []

    total_rows = 0
    chunk_num  = 0

    reader = pd.read_csv(
        DATA_PATH,
        usecols=load_cols,
        parse_dates=["date"],
        chunksize=CHUNK_SIZE,
        low_memory=False,
    )

    for chunk in reader:
        chunk_num += 1
        chunk = chunk.dropna(subset=["date", "source"])
        chunk["source"] = chunk["source"].str.strip().str.lower()

        # build text and drop heavy columns immediately
        chunk["text"] = (
            chunk.get("title",   pd.Series("", index=chunk.index)).fillna("") + " " +
            chunk.get("content", pd.Series("", index=chunk.index)).fillna("")
        ).str.lower()
        chunk.drop(columns=[c for c in TEXT_COLS if c in chunk.columns], inplace=True)
        gc.collect()

        chunk["topic"] = chunk["text"].apply(assign_keyword_topic)

        matched   = chunk[chunk["topic"].notna()].copy()
        unmatched = chunk[chunk["topic"].isna()].copy()

        keep_present = [c for c in KEEP_COLS if c in matched.columns]
        matched_chunks.append(matched[keep_present + ["topic"]])

        if not unmatched.empty:
            unmatched_texts.extend(unmatched["text"].tolist())
            keep_present_u = [c for c in KEEP_COLS if c in unmatched.columns]
            unmatched_meta.append(unmatched[keep_present_u])

        total_rows += len(chunk)
        n_matched = sum(len(c) for c in matched_chunks)
        pct = 100 * n_matched / total_rows if total_rows else 0
        print(f"  chunk {chunk_num:4d} | rows so far: {total_rows:>9,} | "
              f"matched: {n_matched:>9,} ({pct:.1f}%)",
              end="\r", flush=True)

    print()  # newline after progress line

    # LDA for any unmatched articles
    if unmatched_texts:
        lda_labels = fit_lda(unmatched_texts)
        unmatched_df = pd.concat(unmatched_meta, ignore_index=True)
        unmatched_df["topic"] = lda_labels
        all_parts = matched_chunks + [unmatched_df]
    else:
        print(f"  All {total_rows:,} articles matched by keyword rules; LDA skipped.")
        all_parts = matched_chunks

    print("\nAssembling output …", flush=True)
    out = pd.concat(all_parts, ignore_index=True)
    out = out.sort_values("date").reset_index(drop=True)

    # ensure only the output columns that exist are written
    write_cols = [c for c in OUTPUT_COLS if c in out.columns]
    out[write_cols].to_csv(OUTPUT_PATH, index=False)

    size_mb = OUTPUT_PATH.stat().st_size / 1e6
    print(f"\nDone.")
    print(f"  Articles written : {len(out):,}")
    print(f"  Outlets          : {out['source'].nunique():,}")
    if "network" in out.columns:
        print(f"  Networks         : {out['network'].nunique():,}")
    print(f"  Topic distribution:")
    print(out["topic"].value_counts().to_string())
    print(f"\n  Output file : {OUTPUT_PATH}  ({size_mb:.1f} MB)")
    print(f"\nUpload {OUTPUT_PATH} to Google Drive and update DATA_PATH in the")
    print(f"Colab notebook. Also update the load_data() cell — see note below.")
    print()
    print("  In the Colab notebook's load_data cell, change the function to:")
    print("    def load_data(path):")
    print("        df = pd.read_csv(path, parse_dates=['date'])")
    print("        df = df.dropna(subset=['date', 'source', 'topic'])")
    print("        df['source'] = df['source'].str.strip().str.lower()")
    print("        df = df.sort_values('date').reset_index(drop=True)")
    print("        print(f'Loaded {len(df):,} articles ...')")
    print("        return df")
    print("  And skip the extract_topics() call in Cell 6 (topics already assigned).")


if __name__ == "__main__":
    main()
