from pathlib import Path
import warnings
import html
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity


# ------------------------------------------------------------
# 1. APP CONFIGURATION
# ------------------------------------------------------------
st.set_page_config(
   page_title="Product Intelligence & AI-Powered Recommendation System",
    page_icon="🛍️",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "amazon_walmart_cleaned.csv"
MODEL_PATH = BASE_DIR / "models" / "product_recommendation_model.joblib"

MARKETPLACE_OPTIONS = {
    "All Marketplaces": "All",
    "Amazon Only": "Amazon",
    "Walmart Only": "Walmart",
}

# Products scoring below this similarity (%) are not recommended.
DEFAULT_MIN_SIMILARITY = 40


# ------------------------------------------------------------
# 2. HELPER FUNCTIONS
# ------------------------------------------------------------
def find_model_value(model, possible_names):
    """Read a model component using one of the expected dictionary keys."""
    if isinstance(model, dict):
        for name in possible_names:
            if name in model:
                return model[name]
    for name in possible_names:
        if hasattr(model, name):
            return getattr(model, name)
    return None


def clean_text(value, fallback="Not available"):
    if pd.isna(value) or str(value).strip() == "":
        return fallback
    return str(value).strip()


def format_price(row):
    price = row.get("price", np.nan)
    currency = clean_text(row.get("currency", ""), fallback="")
    if pd.isna(price):
        return "Not available"
    try:
        price_text = f"{float(price):,.2f}"
    except (TypeError, ValueError):
        price_text = str(price)
    return f"{price_text} {currency}".strip()


def format_rating(value):
    if pd.isna(value) or str(value).strip() == "":
        return "Not available"
    try:
        return f"{float(value):.1f} / 5"
    except (TypeError, ValueError):
        return str(value)


def get_column_value(row, column, fallback="Not available"):
    if column not in row.index:
        return fallback
    return clean_text(row[column], fallback=fallback)


def get_product_label(row):
    title = get_column_value(row, "product_title", "Untitled product")
    product_id = get_column_value(row, "product_id", "No ID")
    marketplace = get_column_value(row, "source", "Unknown")
    return f"{title} | ID: {product_id} | {marketplace}"


def clear_recommendation_state():
    for key in (
        "recommendation_results",
        "recommendation_query",
        "recommendation_mode",
        "recommendation_source_id",
        "recommendation_settings",
    ):
        st.session_state.pop(key, None)


def marketplace_changed():
    # The product selector is rebuilt using the newly selected marketplace.
    for key in ("product_selection_all", "product_selection_amazon",
                "product_selection_walmart"):
        st.session_state.pop(key, None)
    clear_recommendation_state()


def reset_filters():
    for key in (
        "marketplace_choice",
        "product_selection_all",
        "product_selection_amazon",
        "product_selection_walmart",
        "recommendation_count",
        "min_similarity",
    ):
        st.session_state.pop(key, None)
    clear_recommendation_state()


def show_product_details(row, heading="Selected Product"):
    st.subheader(heading)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Marketplace", get_column_value(row, "source"))
    col2.metric("Price", format_price(row))
    col3.metric("Rating", format_rating(row.get("rating", np.nan)))
    col4.metric("Category", get_column_value(row, "category"))

    st.write(f"**Product:** {get_column_value(row, 'product_title')}")
    st.write(f"**Brand:** {get_column_value(row, 'brand')}")

    description = get_column_value(row, "product_description", "")
    if description:
        with st.expander("View product description"):
            st.write(description)


# ------------------------------------------------------------
# 3. LOAD DATASET AND RECOMMENDATION MODEL
# ------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_dataset(path):
    return pd.read_csv(path)


@st.cache_resource(show_spinner=False)
def load_recommendation_model(path):
    return joblib.load(path)


st.title("🛍️ Product Intelligence & AI-Powered Recommendation System")
st.caption(
    "AI-powered product recommendations using a pretrained Sentence "
    "Transformer model and cosine similarity."
)

if not DATA_PATH.exists():
    st.error(f"Dataset file not found: {DATA_PATH}")
    st.stop()

if not MODEL_PATH.exists():
    st.error(f"Recommendation model not found: {MODEL_PATH}")
    st.info(
        "Please run 03_product_recommendation_engine.py first to create "
        "the saved recommendation model."
    )
    st.stop()

try:
    dataset = load_dataset(str(DATA_PATH))
    model_bundle = load_recommendation_model(str(MODEL_PATH))
except Exception as error:
    st.error("The dataset or recommendation model could not be loaded.")
    st.exception(error)
    st.stop()


# ------------------------------------------------------------
# 4. GET MODEL COMPONENTS AND VERIFY ALIGNMENT
# ------------------------------------------------------------
embedding_matrix = find_model_value(model_bundle, ["embedding_matrix"])
model_products = find_model_value(
    model_bundle, ["product_data", "products", "data"]
)
model_marketplace_column = find_model_value(
    model_bundle, ["marketplace_column"]
)
model_id_column = find_model_value(model_bundle, ["id_column"])

if embedding_matrix is None or model_products is None:
    st.error(
        "The saved model does not contain the expected components "
        "(embedding_matrix, product_data)."
    )
    st.write(
        "Please run the new Step 03 file to create the latest "
        "models/product_recommendation_model.joblib file."
    )
    st.stop()

if not isinstance(model_products, pd.DataFrame):
    try:
        model_products = pd.DataFrame(model_products)
    except Exception:
        st.error("The product data stored in the model could not be read.")
        st.stop()

# Use the exact product order stored with the embedding matrix.
products = model_products.copy().reset_index(drop=True)
matrix = embedding_matrix

if matrix.shape[0] != len(products):
    st.error(
        "The number of products in the saved model does not match the "
        "number of rows in its embedding matrix. Please rerun Step 03."
    )
    st.stop()

required_columns = ["product_id", "product_title", "source"]
missing_columns = [col for col in required_columns if col not in products.columns]
if missing_columns:
    st.error(
        "The saved model is missing required product columns: "
        + ", ".join(missing_columns)
    )
    st.stop()

# The CSV is the source of truth for marketplace labels.
# Do not reorder/filter model products: their row order must match embedding rows.
dataset_required = ["product_id", "source"]
missing_dataset_columns = [col for col in dataset_required if col not in dataset.columns]
if missing_dataset_columns:
    st.error("The cleaned CSV is missing required columns: " + ", ".join(missing_dataset_columns))
    st.stop()

csv_products = dataset.copy()
csv_products["product_id"] = csv_products["product_id"].astype(str).str.strip()
csv_products["source"] = csv_products["source"].astype(str).str.strip().str.casefold()
csv_products["source"] = csv_products["source"].map({
    "amazon": "Amazon",
    "walmart": "Walmart",
})

if csv_products["product_id"].duplicated().any():
    st.error("The cleaned CSV contains duplicate Product IDs.")
    st.stop()

model_ids = products["product_id"].astype(str).str.strip()
csv_ids = csv_products["product_id"].astype(str).str.strip()

if set(csv_ids) != set(model_ids):
    st.error(
        "The cleaned CSV and saved recommendation model do not contain the same Product IDs. "
        "Please regenerate the model using the current cleaned CSV."
    )
    st.stop()

source_lookup = csv_products.set_index("product_id")["source"].to_dict()
products["product_id"] = model_ids
products["source"] = products["product_id"].map(source_lookup)

if products["source"].isna().any():
    st.error("Some model products could not be matched to Amazon or Walmart in the CSV.")
    st.stop()

if len(products) != matrix.shape[0]:
    st.error("Product rows and embedding matrix rows are not aligned. Please rerun Step 03.")
    st.stop()

products = products.reset_index(drop=True)


# ------------------------------------------------------------
# 5. DATASET OVERVIEW
# ------------------------------------------------------------
products["product_title"] = products["product_title"].astype(str).map(html.unescape)
amazon_count = int((products["source"].str.lower() == "amazon").sum())
walmart_count = int((products["source"].str.lower() == "walmart").sum())

st.header("Dataset Overview")
k1, k2, k3 = st.columns(3)
k1.metric("Total Products", f"{len(products):,}")
k2.metric("Amazon Products", f"{amazon_count:,}")
k3.metric("Walmart Products", f"{walmart_count:,}")

st.divider()


# ------------------------------------------------------------
# 6. MARKETPLACE FILTER + PRODUCT SELECTION
# ------------------------------------------------------------
st.header("Find Similar Products")

reset_col, instruction_col = st.columns([1, 3])
with reset_col:
    if st.button("↩ Reset Filters", width="stretch"):
        reset_filters()
        st.rerun()

with instruction_col:
    st.caption(
        "Marketplace filters the product you select. Recommendations search "
        "both Amazon and Walmart and show only products that meet the minimum "
        "similarity score."
    )

selection_col, count_col = st.columns([1, 1])

with selection_col:
    marketplace_label = st.selectbox(
        "Marketplace",
        options=list(MARKETPLACE_OPTIONS.keys()),
        index=0,
        help=(
            "This filters the product selection list only. Recommendations "
            "will include matching products from both Amazon and Walmart."
        ),
        key="marketplace_choice",
        on_change=marketplace_changed,
    )

selected_marketplace = MARKETPLACE_OPTIONS[marketplace_label]

if selected_marketplace == "All":
    filtered_products = products[
        products["source"].isin(["Amazon", "Walmart"])
    ].copy()
    product_widget_key = "product_selection_all"
elif selected_marketplace == "Amazon":
    filtered_products = products[products["source"] == "Amazon"].copy()
    product_widget_key = "product_selection_amazon"
else:
    filtered_products = products[products["source"] == "Walmart"].copy()
    product_widget_key = "product_selection_walmart"

if filtered_products.empty:
    st.warning("No products are available for this marketplace.")
    st.stop()

with count_col:
    number_of_recommendations = st.selectbox(
        "Recommendations per Marketplace",
        options=[3, 5, 10],
        index=1,
        key="recommendation_count",
        help="Maximum number returned separately for Amazon and Walmart.",
    )

min_similarity = st.slider(
    "Minimum Similarity (%)",
    min_value=0,
    max_value=80,
    value=DEFAULT_MIN_SIMILARITY,
    key="min_similarity",
    help="Raise this for stricter matches. Lower it to see more products.",
)
current_settings = (number_of_recommendations, min_similarity)

product_labels = [
    get_product_label(row) for _, row in filtered_products.iterrows()
]
label_to_index = {
    label: int(index)
    for label, index in zip(product_labels, filtered_products.index)
}

selected_label = st.selectbox(
    "Select a Product",
    options=product_labels,
    key=product_widget_key,
)

selected_index = label_to_index[selected_label]
selected_product = products.loc[selected_index]

st.info(
    f"Showing **{len(filtered_products):,}** selectable products for "
    f"**{marketplace_label}**. Recommendations will search both marketplaces."
)

show_product_details(selected_product, "Selected Product")

st.divider()


# ------------------------------------------------------------
# 7. GENERATE CROSS-MARKETPLACE RECOMMENDATIONS
# ------------------------------------------------------------
if st.button("Find Similar Products", type="primary", width="stretch"):
    try:
        similarity_scores = cosine_similarity(
            matrix[[selected_index]], matrix
        ).flatten()

        # Search ALL products, not only the marketplace used for selection.
        # Return up to N similar products from Amazon AND up to N from Walmart.
        all_candidate_indices = np.arange(len(products))
        all_candidate_indices = all_candidate_indices[
            all_candidate_indices != selected_index
        ]

        recommendation_parts = []
        for marketplace in ("Amazon", "Walmart"):
            marketplace_indices = all_candidate_indices[
                products.iloc[all_candidate_indices]["source"].to_numpy() == marketplace
            ]

            # Drop weak matches, so unrelated products are not recommended.
            # A score of exactly zero is never a match.
            scores = similarity_scores[marketplace_indices]
            marketplace_indices = marketplace_indices[
                (scores > 0) & (scores * 100 >= min_similarity)
            ]
               # Recommend only products from the same category.
            categories = products["category"].to_numpy()[marketplace_indices]
            marketplace_indices = marketplace_indices[
                categories == selected_product["category"]
            ]

            ranked_indices = sorted(
                marketplace_indices.tolist(),
                key=lambda idx: (
                    -float(similarity_scores[idx]),
                    str(products.loc[idx, "product_title"]).casefold(),
                ),
            )[:number_of_recommendations]

            if ranked_indices:
                marketplace_results = products.loc[ranked_indices].copy()
                marketplace_results["similarity_score"] = [
                    float(similarity_scores[idx]) * 100 for idx in ranked_indices
                ]
                recommendation_parts.append(marketplace_results)

        if not recommendation_parts:
            clear_recommendation_state()
            st.warning(
                "No products meet the minimum similarity score. "
                "Try lowering it."
            )
        else:
            results = pd.concat(recommendation_parts, ignore_index=True)

            # Defensive checks on the combined results.
            result_ids = results["product_id"].astype(str).str.strip()
            if result_ids.duplicated().any():
                raise ValueError("Duplicate products were found in recommendation results.")

            if (result_ids == str(selected_product["product_id"]).strip()).any():
                raise ValueError("The selected product was included in its own recommendations.")

            st.session_state["recommendation_results"] = results
            st.session_state["recommendation_query"] = get_column_value(
                selected_product, "product_title"
            )
            st.session_state["recommendation_mode"] = marketplace_label
            st.session_state["recommendation_source_id"] = str(
                selected_product["product_id"]
            )
            st.session_state["recommendation_settings"] = current_settings

    except Exception as error:
        clear_recommendation_state()
        st.error("An error occurred while generating recommendations.")
        st.exception(error)


# ------------------------------------------------------------
# 8. DISPLAY RESULTS
# ------------------------------------------------------------
if "recommendation_results" in st.session_state:
    # Do not display stale results if the user changes the marketplace or
    # selected product without generating a new recommendation.
    current_source_id = str(selected_product["product_id"])
    results_are_current = (
        st.session_state.get("recommendation_mode") == marketplace_label
        and st.session_state.get("recommendation_source_id") == current_source_id
        and st.session_state.get("recommendation_settings") == current_settings
    )

    if results_are_current:
        recommendation_df = st.session_state["recommendation_results"]

        st.divider()
        st.header("Recommended Products")
        st.caption(
            f"Results for: {st.session_state['recommendation_query']} | "
            f"Selected from: {st.session_state['recommendation_mode']} | "
            "Recommendations searched across Amazon and Walmart"
        )

        display_df = recommendation_df.copy()
        display_df["Price"] = display_df.apply(format_price, axis=1)
        display_df["Rating"] = display_df["rating"].apply(format_rating) \
            if "rating" in display_df.columns else "Not available"
        display_df["Similarity Score"] = display_df["similarity_score"].map(
            lambda value: f"{value:.2f}%"
        )

        display_columns = [
            ("product_title", "Product"),
            ("source", "Marketplace"),
            ("brand", "Brand"),
            ("category", "Category"),
            ("Price", "Price"),
            ("Rating", "Rating"),
            ("Similarity Score", "Similarity Score"),
        ]
        available_columns = [
            source for source, _ in display_columns if source in display_df.columns
        ]
        rename_columns = {
            source: label
            for source, label in display_columns
            if source in display_df.columns
        }

        st.dataframe(
            display_df[available_columns].rename(columns=rename_columns),
            width="stretch",
            hide_index=True,
        )

        st.subheader("Recommendation Details")
        for marketplace in ("Amazon", "Walmart"):
            marketplace_rows = recommendation_df[
                recommendation_df["source"] == marketplace
            ]
            st.markdown(f"**{marketplace} Recommendations ({len(marketplace_rows)})**")
            if marketplace_rows.empty:
                st.caption(f"No similar enough products found on {marketplace}.")
            for position, (_, row) in enumerate(marketplace_rows.iterrows(), start=1):
                title = get_column_value(row, "product_title", "Untitled product")
                score = float(row["similarity_score"])
                with st.expander(f"{position}. {title} — Similarity: {score:.2f}%"):
                    show_product_details(row, heading="Product Details")

        csv_bytes = recommendation_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Download Recommendations (CSV)",
            data=csv_bytes,
            file_name="product_recommendations.csv",
            mime="text/csv",
            width="content",
        )
    else:
        st.caption(
            "Your selection or settings changed. Click "
            "'Find Similar Products' to generate updated results."
        )

st.divider()
st.caption(
    "Note: Similarity Score measures similarity in meaning between "
    "product records. It is not a probability, product-quality score, "
    "sales forecast, or model accuracy."
)
