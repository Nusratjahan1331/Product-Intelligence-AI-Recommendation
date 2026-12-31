# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from IPython.display import display

# Load cleaned dataset
df_clean = pd.read_csv("amazon_walmart_cleaned.csv")

# Check dataset
print("Dataset loaded successfully!")

# # 1. Basic Dataset Information

print("Dataset Shape:", df_clean.shape)

print("\nDataset Information:")
df_clean.info()


# # 2. Statistical Summary

print("\nNumerical Summary:")
print(df_clean.describe())


# # 3. Categorical Summary

print("\nCategorical Summary:")
print(df_clean.describe(include="object"))


# # 4. Unique Values

print("\nTotal Products:", df_clean["product_id"].nunique())

print("Total Brands:", df_clean["brand"].nunique())

print("Total Categories:", df_clean["category"].nunique())


# # 5. Marketplace Count

print("\nMarketplace Distribution:")
print(df_clean["source"].value_counts())

#Product price distribution

plt.figure(figsize=(8,5))

sns.histplot(
    data=df_clean,
    x="price",
    bins=20,
    kde=True
)

plt.title("Product Price Distribution")
plt.xlabel("Price")
plt.ylabel("Number of Products")

plt.show()
g = sns.displot(
    data=df_clean,
    x="price",
    col="source",
    bins=15,
    kde=True,
    height=4
)

g.set_axis_labels("Price (marketplace currency)", "Product Count")
plt.show()

#product ratind distribution
plt.figure(figsize=(8,5))

sns.histplot(
    data=df_clean,
    x="rating",
    bins=10,
    kde=True
)

plt.title("Product Rating Distribution")
plt.xlabel("Product Rating")
plt.ylabel("Number of Products")

plt.show()

#Product avialablity
plt.figure(figsize=(9,5))

sns.countplot(
    data=df_clean,
    x="availability",
    order=df_clean["availability"].value_counts().index
)

plt.title("Product Availability Analysis")
plt.xlabel("Availability")
plt.ylabel("Product Count")
plt.xticks(rotation=20)

# plt.show()

#Bivariate analysis
#Price vs rating

plt.figure(figsize=(8,5))

sns.scatterplot(
    data=df_clean,
    x="price",
    y="rating",
    hue="source"
)

plt.title("Product Price vs Rating")
plt.xlabel("Price")
plt.ylabel("Rating")

plt.show()

#Rating Count vs Rating
plt.figure(figsize=(8,5))

sns.scatterplot(
    data=df_clean,
    x="rating_count",
    y="rating"
)

plt.title("Rating Count vs Product Rating")
plt.xlabel("Rating Count")
plt.ylabel("Product Rating")

plt.show()

#Categorical Analysis

#Products by Category
category_counts = (
    df_clean["category"]
    .value_counts()
    .head(10)
)

plt.figure(figsize=(10,5))

sns.barplot(
    x=category_counts.values,
    y=category_counts.index
)

plt.title("Top Product Categories")
plt.xlabel("Number of Products")
plt.ylabel("Category")

plt.show()

#Top 10 Brands by Average Rating

brand_rating = (
    df_clean.groupby("brand")["rating"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(10,5))

sns.barplot(
    x=brand_rating.values,
    y=brand_rating.index
)

plt.title("Top 10 Brands by Average Rating")
plt.xlabel("Average Rating")
plt.ylabel("Brand")

plt.show()

#Review & Customer Analysis
#Review Rating Distribution
plt.figure(figsize=(8,5))

sns.countplot(
    data=df_clean,
    x="review_rating"
)

plt.title("Customer Review Rating Distribution")
plt.xlabel("Review Rating")
plt.ylabel("Number of Reviews")

plt.show()

#Helpful Votes Analysis
plt.figure(figsize=(8,5))

sns.histplot(
    data=df_clean,
    x="helpful_votes",
    bins=15,
    kde=True
)

plt.title("Helpful Votes Distribution")
plt.xlabel("Helpful Votes")
plt.ylabel("Number of Reviews")

plt.show()

#Review Sentiment Analysis
from textblob import TextBlob

# Keep rows with review text
review_df = df_clean.dropna(subset=["review_text"]).copy()

# Calculate sentiment polarity
review_df["sentiment_score"] = (
    review_df["review_text"]
    .apply(lambda x: TextBlob(str(x)).sentiment.polarity)
)

# Assign sentiment labels
def classify_sentiment(score):
    if score > 0:
        return "Positive"
    elif score < 0:
        return "Negative"
    else:
        return "Neutral"

review_df["sentiment"] = (
    review_df["sentiment_score"].apply(classify_sentiment)
)

display(review_df[[
    "review_text",
    "sentiment_score",
    "sentiment"
]].head())
plt.figure(figsize=(7,5))

sns.countplot(
    data=review_df,
    x="sentiment",
    order=["Positive", "Neutral", "Negative"]
)

plt.title("Customer Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")

plt.show()

#Outlier & Correlation Analysis
#Price Outlier Detection

plt.figure(figsize=(8,5))

sns.boxplot(
    data=df_clean,
    x="source",
    y="price"
)

plt.title("Price Outlier Analysis by Marketplace")
plt.xlabel("Marketplace")
plt.ylabel("Price")

plt.show()

#Numerical Correlation
numeric_cols = [
    "price",
    "was_price",
    "discount_pct",
    "rating",
    "rating_count",
    "review_rating",
    "helpful_votes"
]

correlation = df_clean[numeric_cols].corr()

plt.figure(figsize=(10,7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Numerical Feature Correlation Heatmap")
plt.show()

