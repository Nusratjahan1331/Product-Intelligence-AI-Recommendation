USE product_analysis;
GO

SELECT TOP 5 *
FROM Amazon_Walmart_Product;

SELECT COUNT(*) AS Total_Products
FROM Amazon_Walmart_Product;

--Part 1 — Product & Marketplace Analysis
--Business Question 1. How many products are available on Amazon and Walmart?
SELECT
    source,
    COUNT(*) AS Total_Products
FROM Amazon_Walmart_Product
GROUP BY source;

--Business Question 2. Which marketplace has more unique products?
SELECT
    source,
    COUNT(DISTINCT product_id) AS Unique_Products
FROM Amazon_Walmart_Product
GROUP BY source;


--Part 2 — Pricing Analysis
--Business Question 3. What is the average product price on Amazon vs Walmart?
SELECT
    source,
    currency,
    ROUND(AVG(price), 2) AS Average_Price,
    MIN(price) AS Minimum_Price,
    MAX(price) AS Maximum_Price
FROM Amazon_Walmart_Product
GROUP BY source, currency;


--Business Question 4. Which products have the highest prices?
SELECT TOP 10
    product_id,
    brand,
    category,
    price,
    currency,
    source
FROM Amazon_Walmart_Product
ORDER BY price DESC;


--Part 3 — Discount Analysis
--Business Question 5. Which marketplace offers the highest average discount?
SELECT
    source,
    ROUND(AVG(discount_pct), 2) AS Average_Discount,
    MAX(discount_pct) AS Maximum_Discount
FROM Amazon_Walmart_Product
GROUP BY source;


--Business Question 6. Which products offer discounts greater than 30%?
SELECT
    product_id,
    brand,
    category,
    price,
    was_price,
    discount_pct,
    source
FROM Amazon_Walmart_Product
WHERE discount_pct > 30
ORDER BY discount_pct DESC;


--Part 4 — Brand & Category Performance
--Business Question 7. Which product categories have the highest number of products?
SELECT
    category,
    COUNT(*) AS Total_Products
FROM Amazon_Walmart_Product
GROUP BY category
ORDER BY Total_Products DESC;


--Business Question 8. Which brands have the highest average customer ratings?
SELECT
    brand,
    ROUND(AVG(rating), 2) AS Average_Rating,
    COUNT(*) AS Total_Products
FROM Amazon_Walmart_Product
GROUP BY brand
HAVING COUNT(*) >= 2
ORDER BY Average_Rating DESC;


--Part 5 — Customer Rating Analysis
--Business Question 9. Which products have the highest customer ratings and review counts?
SELECT TOP 10
    product_id,
    brand,
    rating,
    rating_count,
    source
FROM Amazon_Walmart_Product
WHERE rating IS NOT NULL
ORDER BY rating DESC, rating_count DESC;


--Business Question 10. How does average customer rating differ between Amazon and Walmart?
SELECT
    source,
    ROUND(AVG(rating), 2) AS Average_Rating,
    ROUND(AVG(rating_count), 2) AS Average_Review_Count
FROM Amazon_Walmart_Product
GROUP BY source;


--Part 6 — Customer Review Analysis
--Business Question 11. What is the average review rating for each marketplace?
SELECT
    source,
    ROUND(AVG(review_rating), 2) AS Average_Review_Rating,
    COUNT(review_rating) AS Total_Reviews
FROM Amazon_Walmart_Product
GROUP BY source;


--Business Question 12. Which customer reviews received the highest helpful votes?
SELECT TOP 10
    product_id,
    review_title,
    review_rating,
    helpful_votes,
    verified_purchase
FROM Amazon_Walmart_Product
ORDER BY helpful_votes DESC;


--Part 7 — Availability & Fulfillment Analysis
--Business Question 13. What is the product availability status across marketplaces?
SELECT
    source,
    availability,
    COUNT(*) AS Total_Products
FROM Amazon_Walmart_Product
GROUP BY source, availability
ORDER BY source;


--Business Question 14. Which fulfillment method is most commonly used?
SELECT
    source,
    fulfillment,
    COUNT(*) AS Total_Products
FROM Amazon_Walmart_Product
GROUP BY source, fulfillment
ORDER BY Total_Products DESC;



--Part 8 — Final Business Insights
--Business Question 15. Which marketplace performs better in terms of price, discount and customer rating?
SELECT
    source,
    currency,
    COUNT(*) AS Total_Products,
    ROUND(AVG(price), 2) AS Average_Price,
    ROUND(AVG(discount_pct), 2) AS Average_Discount,
    ROUND(AVG(rating), 2) AS Average_Rating,
    SUM(rating_count) AS Total_Ratings
FROM Amazon_Walmart_Product
GROUP BY source, currency
ORDER BY Average_Rating DESC;

--Root Cause Analysis(RCA)
--Q16. Which product categories are responsible for Walmart's lower customer ratings?

SELECT
    category,
    COUNT(*) AS Total_Products,
    ROUND(AVG(rating), 2) AS Average_Rating,
    SUM(rating_count) AS Total_Ratings
FROM Amazon_Walmart_Product
WHERE source = 'Walmart'
GROUP BY category
ORDER BY Average_Rating ASC;

--Q17. Which brands have the lowest customer ratings on Walmart?

SELECT
    brand,
    COUNT(*) AS Total_Products,
    ROUND(AVG(rating), 2) AS Average_Rating
FROM Amazon_Walmart_Product
WHERE source = 'Walmart'
GROUP BY brand
HAVING COUNT(*) >= 2
ORDER BY Average_Rating ASC;

--Q18. Are higher discounts associated with lower customer ratings?

SELECT
    source,
    CASE
        WHEN discount_pct < 10 THEN 'Low Discount'
        WHEN discount_pct < 30 THEN 'Medium Discount'
        ELSE 'High Discount'
    END AS Discount_Category,
    ROUND(AVG(rating), 2) AS Average_Rating,
    COUNT(*) AS Total_Products
FROM Amazon_Walmart_Product
GROUP BY source,
    CASE
        WHEN discount_pct < 10 THEN 'Low Discount'
        WHEN discount_pct < 30 THEN 'Medium Discount'
        ELSE 'High Discount'
    END
ORDER BY source, Average_Rating;

--Q19. Which marketplace has more low-rated products?

SELECT
    source,
    COUNT(*) AS Total_Products,
    SUM(CASE WHEN rating <= 2 THEN 1 ELSE 0 END)
        AS Low_Rated_Products,
    ROUND(
        100.0 * SUM(CASE WHEN rating <= 2 THEN 1 ELSE 0 END)
        / NULLIF(COUNT(rating), 0), 2
    ) AS Low_Rating_Percentage
FROM Amazon_Walmart_Product
GROUP BY source;

--Q20. Does product availability affect customer ratings?

SELECT
    source,
    availability,
    COUNT(*) AS Total_Products,
    ROUND(AVG(rating), 2) AS Average_Rating
FROM Amazon_Walmart_Product
GROUP BY source, availability
ORDER BY source, Average_Rating;

--Q21. Which marketplace receives more negative customer reviews?

SELECT
    source,
    COUNT(*) AS Total_Reviews,
    SUM(CASE WHEN review_rating <= 2 THEN 1 ELSE 0 END)
        AS Negative_Reviews,
    ROUND(
        100.0 * SUM(CASE WHEN review_rating <= 2 THEN 1 ELSE 0 END)
        / NULLIF(COUNT(review_rating), 0), 2
    ) AS Negative_Review_Percentage
FROM Amazon_Walmart_Product
GROUP BY source;
