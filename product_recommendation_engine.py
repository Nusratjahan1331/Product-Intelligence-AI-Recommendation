"""
03_product_recommendation_engine.py

AI-powered product recommendation engine for the Amazon + Walmart dataset.
Uses a pretrained Sentence Transformer model to compare product meaning.
Modes:
1. All Marketplaces
2. Amazon Only
3. Walmart Only

Run from the project folder:
    python 03_product_recommendation_engine.py
"""

from pathlib import Path
import re
import sys

import joblib
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------
# FILE PATHS
# Keep this Python file in the same folder as amazon_walmart_cleaned.csv
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "amazon_walmart_cleaned.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "product_recommendation_model.joblib"
OUTPUT_PATH = BASE_DIR / "product_recommendation_results.csv"

MARKETPLACE_COLUMN = "source"
ID_COLUMN = "product_id"
TITLE_COLUMN = "product_title"

# Pretrained AI language model (downloaded once, then runs on your computer).
AI_MODEL_NAME = "all-MiniLM-L6-v2"

# Order matters: the model reads only the first part of very long text,
# so category and title come before the description.
TEXT_COLUMNS = ["category", "subcategory", "product_title", "product_description"]


def clean_text(value):
    """Convert missing values to empty text and normalize whitespace."""
    if pd.isna(value):
        return ""
    value = re.sub(r"\s+", " ", str(value)).strip()
    if value.lower() in {"not available", "nan", "none"}:
        return ""
    return value


def build_text(row):
    """Join the product fields into one piece of text for the AI model."""
    parts = [clean_text(row[column]) for column in TEXT_COLUMNS]
    return ". ".join(part for part in parts if part)


def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found:\n{DATASET_PATH}\n\n"
            "Place amazon_walmart_cleaned.csv in the same folder "
            "as this Python file."
        )

    data = pd.read_csv(DATASET_PATH, dtype={ID_COLUMN: str})

    required = [MARKETPLACE_COLUMN, ID_COLUMN, TITLE_COLUMN]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Required dataset columns are missing: {missing}")

    data[MARKETPLACE_COLUMN] = (
        data[MARKETPLACE_COLUMN].astype(str).str.strip().str.title()
    )
    data[ID_COLUMN] = data[ID_COLUMN].astype(str).str.strip()

    # Use only the two marketplaces supported by this project.
    data = data[data[MARKETPLACE_COLUMN].isin(["Amazon", "Walmart"])].copy()

    if data.empty:
        raise ValueError("No Amazon or Walmart records were found in source column.")

    # Build one searchable text field from available product attributes.
    for column in TEXT_COLUMNS:
        if column not in data.columns:
            data[column] = ""

    data["recommendation_text"] = data.apply(build_text, axis=1)

    data["recommendation_text"] = data["recommendation_text"].replace("", "no product text")
    data = data.reset_index(drop=True)

    return data


def build_and_save_model(data):
    """Turn every product into an AI embedding and save the results."""
    ai_model = SentenceTransformer(AI_MODEL_NAME)
    embedding_matrix = ai_model.encode(
        data["recommendation_text"].tolist(),
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_bundle = {
        "ai_model_name": AI_MODEL_NAME,
        "embedding_matrix": embedding_matrix,
        "product_data": data,
        "marketplace_column": MARKETPLACE_COLUMN,
        "id_column": ID_COLUMN,
    }
    joblib.dump(model_bundle, MODEL_PATH)

    return model_bundle


def show_dataset_summary(data):
    print("\n" + "=" * 68)
    print("AMAZON + WALMART PRODUCT DATASET")
    print("=" * 68)
    print(f"Total products: {len(data)}")
    counts = data[MARKETPLACE_COLUMN].value_counts()
    print(f"Amazon products: {counts.get('Amazon', 0)}")
    print(f"Walmart products: {counts.get('Walmart', 0)}")
    print(f"Marketplace column used: {MARKETPLACE_COLUMN}")
    print("=" * 68)


def choose_marketplace_mode():
    print("\nSelect recommendation mode:")
    print("1. All Marketplaces (Amazon + Walmart)")
    print("2. Amazon Only")
    print("3. Walmart Only")

    choices = {
        "1": ("All Marketplaces", None),
        "2": ("Amazon Only", "Amazon"),
        "3": ("Walmart Only", "Walmart"),
    }

    while True:
        choice = input("\nEnter 1, 2, or 3: ").strip()
        if choice in choices:
            return choices[choice]
        print("Invalid choice. Please enter 1, 2, or 3.")


def recommend_products(model_bundle, selected_product_id, mode_name,
                       marketplace_filter=None, top_n=5):
    data = model_bundle["product_data"].copy()
    matrix = model_bundle["embedding_matrix"]

    selected_matches = data.index[data[ID_COLUMN] == selected_product_id].tolist()
    if not selected_matches:
        raise ValueError(f"Product ID '{selected_product_id}' was not found.")

    selected_index = selected_matches[0]
    selected_product = data.loc[selected_index]

    # Filter recommendation candidates by selected mode.
    candidates = data.copy()
    if marketplace_filter is not None:
        candidates = candidates[
            candidates[MARKETPLACE_COLUMN] == marketplace_filter
        ]

    # Never recommend the selected product itself.
    candidates = candidates[candidates[ID_COLUMN] != selected_product_id]

    if candidates.empty:
        return selected_product, pd.DataFrame()

    candidate_indices = candidates.index.to_list()
    scores = cosine_similarity(
        matrix[[selected_index]],
        matrix[candidate_indices]
    ).flatten()

    candidates["similarity_score"] = scores
    candidates = candidates.sort_values(
        by=["similarity_score", TITLE_COLUMN],
        ascending=[False, True]
    ).head(top_n).copy()

    candidates["similarity_score_pct"] = (
        candidates["similarity_score"] * 100
    ).round(2)

    return selected_product, candidates


def display_recommendations(selected_product, recommendations, mode_name):
    print("\n" + "=" * 78)
    print("SELECTED PRODUCT")
    print("=" * 78)
    print(f"Product ID : {selected_product[ID_COLUMN]}")
    print(f"Marketplace: {selected_product[MARKETPLACE_COLUMN]}")
    print(f"Product    : {selected_product[TITLE_COLUMN]}")
    print(f"Mode       : {mode_name}")

    if recommendations.empty:
        print("\nNo eligible recommendation candidates were found for this mode.")
        return

    print("\n" + "=" * 78)
    print("RECOMMENDED PRODUCTS")
    print("=" * 78)

    for rank, (_, row) in enumerate(recommendations.iterrows(), start=1):
        print(f"\n{rank}. {row[TITLE_COLUMN]}")
        print(f"   Marketplace      : {row[MARKETPLACE_COLUMN]}")
        print(f"   Product ID       : {row[ID_COLUMN]}")
        print(f"   Similarity Score : {row['similarity_score_pct']:.2f}%")
        if "price" in row.index:
            currency = row.get("currency", "")
            print(f"   Price            : {row.get('price', 'N/A')} {currency}")
        if "product_url" in row.index:
            print(f"   Product URL      : {row.get('product_url', '')}")

    print("\nNote: Similarity Score measures similarity in meaning. "
          "It is not a purchase probability or product-quality rating.")


def save_recommendations(selected_product, recommendations, mode_name):
    if recommendations.empty:
        print("\nNo results to save.")
        return

    output = recommendations.copy()
    output.insert(0, "selected_product_id", selected_product[ID_COLUMN])
    output.insert(1, "selected_product_title", selected_product[TITLE_COLUMN])
    output.insert(2, "recommendation_mode", mode_name)

    preferred_columns = [
        "selected_product_id",
        "selected_product_title",
        "recommendation_mode",
        "source",
        "product_id",
        "product_title",
        "brand",
        "category",
        "price",
        "currency",
        "rating",
        "rating_count",
        "similarity_score_pct",
        "product_url",
    ]
    columns = [column for column in preferred_columns if column in output.columns]
    output[columns].to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"\nResults saved to:\n{OUTPUT_PATH}")


def main():
    print("\nLoading cleaned Amazon + Walmart dataset...")
    data = load_dataset()
    show_dataset_summary(data)

    print("\nBuilding AI recommendation model using BOTH marketplaces...")
    model_bundle = build_and_save_model(data)
    print(f"Embedding matrix shape: {model_bundle['embedding_matrix'].shape}")
    print(f"Model saved to: {MODEL_PATH}")

    mode_name, marketplace_filter = choose_marketplace_mode()

    # In Amazon Only / Walmart Only mode, show product IDs from that
    # marketplace so the user is not confused by rows from the other source.
    if marketplace_filter is None:
        selectable_products = data.copy()
        print("\nAvailable product IDs (first 15 from both marketplaces):")
    else:
        selectable_products = data[
            data[MARKETPLACE_COLUMN] == marketplace_filter
        ].copy()
        print(f"\nAvailable {marketplace_filter} product IDs (first 15):")

    for _, row in selectable_products[[ID_COLUMN, MARKETPLACE_COLUMN, TITLE_COLUMN]].head(15).iterrows():
        print(f"{row[ID_COLUMN]} | {row[MARKETPLACE_COLUMN]} | {row[TITLE_COLUMN]}")

    selected_product_id = input(
        f"\nEnter a Product ID from the list above to get {mode_name} recommendations: "
    ).strip()

    if selected_product_id not in set(selectable_products[ID_COLUMN]):
        print(f"\nPlease enter a valid Product ID from the {mode_name} list.")
        sys.exit(1)

    top_n_text = input("How many recommendations? Press Enter for 5: ").strip()
    if top_n_text == "":
        top_n = 5
    else:
        try:
            top_n = int(top_n_text)
            if top_n < 1:
                raise ValueError
        except ValueError:
            print("Invalid number. Using 5 recommendations.")
            top_n = 5

    try:
        selected_product, recommendations = recommend_products(
            model_bundle=model_bundle,
            selected_product_id=selected_product_id,
            mode_name=mode_name,
            marketplace_filter=marketplace_filter,
            top_n=top_n,
        )
    except ValueError as error:
        print(f"\nError: {error}")
        sys.exit(1)

    display_recommendations(selected_product, recommendations, mode_name)
    save_recommendations(selected_product, recommendations, mode_name)

    print("\nRecommendation engine completed successfully.")


if __name__ == "__main__":
    main()
