import pandas as pd
import numpy as np
import os
from IPython.display import display
#load dataset
df = pd.read_csv("ecommerce_product_dataset_amazon_walmart.csv")

#Create a copy of original dataset
df_clean=df.copy()
print('Original Dataset Shape:', df.shape)
print("Working Dataset Shape:", df_clean)

# #Missing values Treatement
text_columns=[
    'seller',
    'fulfillment',
    'product_description'
]
for col in text_columns:
    df_clean[col]=df_clean[col].fillna("Not Available")

print("Missing value treatment completed")

#Data type conversition

# Review Date Conversion
df_clean['review_date'] = pd.to_datetime(
    df_clean['review_date'],
    errors='coerce'
)

# # Verified Purchase Conversion
df_clean['verified_purchase'] = (
    df_clean['verified_purchase']
    .astype(str)
    .str.strip()
    .str.lower()
    .map({'yes': True, 'no': False})
    .astype('boolean')
)

# # Check Data Types
print(df_clean.dtypes)

#Text standardization
text_columns=[
    'source',
    'brand',
    'category',
    'subcategory',
    'availability',
    'seller',
    'fulfillment',
    'currency',
    'verified_purchase'
]
for col in text_columns:
    if col in df_clean.columns:
        df_clean[col]=df_clean[col].apply(
            lambda x:x.strip() if isinstance(x,str) else x
        )
df_clean['source']=df_clean['source'].str.title()

#Standardize availability
df_clean['availability']=(
    df_clean['availability'].str.lower().str.strip()
    .replace({'in stock':'In Stock','out of stock':'Out of Stock',
              'unavailable for selected delivery location':'Unavailable for Selected Delivery Location'})
)

#Standardize currency
df_clean["currency"]=df_clean['currency'].str.upper()

#Price and discount validation
invalid_price=df_clean[
    df_clean['price'].isna()|
    (df_clean['price']<=0)
]
print("Invalid Price Records")
from IPython.display import display
display(invalid_price)
print(invalid_price)

invalid_was_price=df_clean[
    df_clean['was_price'].notna()&
    (df_clean['was_price']<=df_clean['price'])
]
print("Invalid Original Price Records")
display(invalid_was_price)

# Calculate discount percentage from original and current price

df_clean['calculated_discount_pct'] = np.where(
    df_clean['was_price'].notna() &
    (df_clean['was_price'] > df_clean['price']),

    ((df_clean['was_price'] - df_clean['price'])
     / df_clean['was_price']) * 100,

    np.nan
)

# # Compare original and calculated discount
df_clean[
    ['source', 'price', 'was_price', 'discount_pct',
     'calculated_discount_pct', 'currency']
].head(15)

df_clean['discount_difference'] = (
    df_clean['discount_pct']
    - df_clean['calculated_discount_pct']
)

df_clean[
    ['source', 'discount_pct',
     'calculated_discount_pct', 'discount_difference']
].head(15)

#check review missing values
review_columns = [
    'review_rating',
    'review_title',
    'review_text',
    'review_date',
    'verified_purchase',
    'helpful_votes'
]

review_missing = pd.DataFrame({
    'Missing_Count': df_clean[review_columns].isnull().sum(),
    'Missing_Percentage': (
        df_clean[review_columns].isnull().mean() * 100
    ).round(2)
})

display(review_missing)

# Remove extra spaces from review text

for col in ['review_title', 'review_text']:
    df_clean[col] = df_clean[col].apply(
        lambda x: ' '.join(x.split())
        if isinstance(x, str) else x
    )

print("Review text cleaning completed!")

invalid_reviews = df_clean[
    df_clean['review_rating'].notna() &
    (
        (df_clean['review_rating'] < 1) |
        (df_clean['review_rating'] > 5)
    )
]

print("Invalid Review Ratings:")
display(invalid_reviews)

invalid_votes = df_clean[
    df_clean['helpful_votes'].notna() &
    (
        (df_clean['helpful_votes'] < 0) |
        (df_clean['helpful_votes'] % 1 != 0)
    )
]

print("Invalid Helpful Votes:")
display(invalid_votes)

invalid_dates = df_clean[
    df_clean['review_date'].isna()
]

print("Missing or Invalid Review Dates:")
display(invalid_dates)

print("========== FINAL DATA VALIDATION ==========")

print("\nDataset Shape:")
print(df_clean.shape)

print("\nMissing Values:")
print(df_clean.isnull().sum())

print("\nDuplicate Rows:")
print(df_clean.duplicated().sum())

print("\nDuplicate Product IDs:")
print(df_clean['product_id'].duplicated().sum())

print("\nData Types:")
print(df_clean.dtypes)

print("\nCleaning Completed!")

df_clean.to_csv(
    "amazon_walmart_cleaned.csv",
    index=False
)

print("Cleaned Dataset Saved Successfully!")