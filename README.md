# Product Intelligence Dashboard with AI-Powered Recommendations

Amazon vs Walmart product analysis using Python, SQL and Power BI, with a product recommendation app built with Sentence Transformers and Streamlit.

## Project Overview

This project looks at **77 products (40 from Amazon and 37 from Walmart)** to compare pricing, discounts, ratings, reviews and availability. It covers data cleaning, exploratory data analysis, SQL business questions, a 4-page Power BI dashboard and an AI recommendation app.

## Dashboard Links

Click a name to view that dashboard page.

- [1. Executive Overview](https://github.com/Nusratjahan1331/Product-Intelligence-AI-Recommendation/blob/main/Dashboard%20screenshots/Executive%20overview.png)
- [2. Products & Pricing](https://github.com/Nusratjahan1331/Product-Intelligence-AI-Recommendation/blob/main/Dashboard%20screenshots/Products%20%26%20pricing.png)
- [3. Ratings & Reviews](https://github.com/Nusratjahan1331/Product-Intelligence-AI-Recommendation/blob/main/Dashboard%20screenshots/Ratings%20%26%20review.png)
- [4. Availability & Marketplace](https://github.com/Nusratjahan1331/Product-Intelligence-AI-Recommendation/blob/main/Dashboard%20screenshots/Availability%20%26%20Marketplace%20.png)

## Tools Used

| Area | Tools |
|---|---|
| Data cleaning and EDA | Python, pandas, NumPy, Matplotlib, Seaborn, TextBlob |
| Business questions | SQL Server |
| Dashboard | Power BI |
| AI recommendation | Sentence Transformers (`all-MiniLM-L6-v2`), scikit-learn |
| Web app | Streamlit |

---

## Power BI Dashboard

### 1. Executive Overview

A quick summary of the whole dataset: total products, average rating, average discount, number of brands, products by marketplace and category, availability and top-rated brands.

🔗 **[Open Executive Overview screenshot](https://github.com/Nusratjahan1331/Product-Intelligence-AI-Recommendation/blob/main/Dashboard%20screenshots/Executive%20overview.png)**

![Executive Overview](Dashboard%20screenshots/Executive%20overview.png)

### 2. Products & Pricing

Price and discount analysis: average price per marketplace, Amazon price by category, Walmart discount by brand, and the most expensive products and brands.

🔗 **[Open Products and Pricing screenshot](https://github.com/Nusratjahan1331/Product-Intelligence-AI-Recommendation/blob/main/Dashboard%20screenshots/Products%20%26%20pricing.png)**

![Products and Pricing](Dashboard%20screenshots/Products%20%26%20pricing.png)

### 3. Ratings & Reviews

Customer feedback: review rating distribution, review rating by brand, brands with the most ratings, helpful votes, and price against product rating.

🔗 **[Open Ratings and Reviews screenshot](https://github.com/Nusratjahan1331/Product-Intelligence-AI-Recommendation/blob/main/Dashboard%20screenshots/Ratings%20%26%20review.png)**

![Ratings and Reviews](Dashboard%20screenshots/Ratings%20%26%20review.png)

### 4. Availability & Marketplace

Stock status by marketplace and category, plus how much fulfillment data was captured.

🔗 **[Open Availability and Marketplace screenshot](https://github.com/Nusratjahan1331/Product-Intelligence-AI-Recommendation/blob/main/Dashboard%20screenshots/Availability%20%26%20Marketplace%20.png)**

![Availability and Marketplace](Dashboard%20screenshots/Availability%20%26%20Marketplace%20.png)

---

## AI-Powered Product Recommendation

### How it works

1. The text of each product is turned into an embedding (a list of numbers that represents its meaning) using the pretrained `all-MiniLM-L6-v2` model.
2. Cosine similarity compares the selected product with the other products.
3. Only products from the **same category** that reach the **minimum similarity score** (default 40%) are recommended.
4. Results from Amazon and Walmart are shown separately and can be downloaded as a CSV file.

The model is pretrained; it was not trained on this dataset. The similarity score shows how close two products are in meaning. It is not an accuracy or quality score.

### Step 1: App home

The overview of the dataset and the search settings: marketplace, number of recommendations and minimum similarity.

🔗 **[Open App home screenshot](https://github.com/Nusratjahan1331/Product-Intelligence-AI-Recommendation/blob/main/Dashboard%20screenshots/All%20marketplace.png)**

![App home](Dashboard%20screenshots/All%20marketplace.png)

### Step 2: Select a product

Choose a product to see its marketplace, price, rating, category and brand.

🔗 **[Open Selected product screenshot](https://github.com/Nusratjahan1331/Product-Intelligence-AI-Recommendation/blob/main/Dashboard%20screenshots/selected%20products.png)**

![Selected product](Dashboard%20screenshots/selected%20products.png)

### Step 3: View recommendations

Example: for a TCL 65" TV, the app recommends five other TVs with similarity scores from 69.76% to 88.31%.

🔗 **[Open Recommended products screenshot](https://github.com/Nusratjahan1331/Product-Intelligence-AI-Recommendation/blob/main/Dashboard%20screenshots/recommendation.png)**

![Recommended products](Dashboard%20screenshots/recommendation.png)

### Step 4: Recommendation details

Recommendations are grouped by marketplace. If nothing is similar enough, the app says so instead of showing unrelated products.

🔗 **[Open Recommendation details screenshot](https://github.com/Nusratjahan1331/Product-Intelligence-AI-Recommendation/blob/main/Dashboard%20screenshots/recommendation%20details.png)**

![Recommendation details](Dashboard%20screenshots/recommendation%20details.png)

---

## Key Findings

- The average product rating is **4.46**.
- The average price is **€22.54 on Amazon** and **$312.05 on Walmart**. The currencies and product mix are different, so these are not directly comparable.
- **13 products** have discount data, all from Walmart, with an average discount of **17.62%**. Amazon has no discount data.
- Price shows only a weak relationship with product rating.
- **25 Amazon products** are unavailable for the selected delivery location.

## Project Files

| File | Description |
|---|---|
| `ecommerce_product_dataset_amazon_walmart.csv` | Raw dataset |
| `Data_cleaning.py` | Cleans the raw data |
| `amazon_walmart_cleaned.csv` | Cleaned dataset |
| `Amazon_walmart_EDA.py` | Exploratory data analysis |
| `Product Intelligence.sql` | SQL business questions and analysis |
| `Product Intelligence project.pbix` | Power BI dashboard |
| `product_recommendation_engine.py` | Builds the recommendation model |
| `streamlit_app_cross_marketplace.py` | Streamlit web app |
| `requirements.txt` | Python libraries |

## How to Run

```bash
pip install -r requirements.txt
python Data_cleaning.py
python Amazon_walmart_EDA.py
python product_recommendation_engine.py
python -m streamlit run streamlit_app_cross_marketplace.py
```

The first run of the recommendation engine downloads the AI model, so it needs an internet connection. The engine then shows a menu; once the model is saved, press `Ctrl+C` to exit and start the app.

## Limitations

- The dataset is small and is a single snapshot.
- There is no sales or profit data.
- Amazon has one review per product.
- Recommendation accuracy has not been formally measured.

## Author

**Most. Nusrat Jahan**
MSc Data Analysis student, Universiti Utara Malaysia
