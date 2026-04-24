# Anomaly Detection

## Description

This project focuses on anomaly detection using Walmart retail sales data.  
The goal is to identify unusual patterns in weekly sales and promotional activities across different Walmart stores.


## Data
- Dataset: [Walmart Cleaned Data](https://www.kaggle.com/datasets/ujjwalchowdhury/walmartcleaned)
- Time range: 2010-02-05 to 2012-11-01 (weekly data)

Each row represents a store–department observation per week.

| Column | Data Type | Description                                                                 |
|--------|-----------|-----------------------------------------------------------------------------|
| Store  | int64     | The store number                                                            |
| IsHoliday | int64     | Whether the week is a holiday week (1 = holiday week, 0 = non-holiday week) |
| Dept | float64   | Department ID representing different product categories                     |
| Weekly_Sales | float64   | Weekly sales amount for a store and department (in USD)                     |
| Temperature | float64   | Average temperature during the week (°C)                                    |
| Fuel_Price | float64   | Local fuel price (USD)                                                      |
| MarkDown1 | float64   | Promotion discount amount type 1                                            |
| MarkDown2 | float64   | Promotion discount amount type 2                                            |
| MarkDown3 | float64   | Promotion discount amount type 3                                            |
| MarkDown4 | float64   | Promotion discount amount type 4                                            |
| MarkDown5 | float64   | Promotion discount amount type 5                                            |
| CPI | float64   | Consumer Price Index                                                        |
| Unemployment | float64   | Local unemployment rate                                                     |
| Type | int64     | Depends on the size. Unique Values 1,2,3                                    |
| Size | int64     | Store size (store scale indicator)                                          |

## K Nearest Neighbors (KNN)
We applied a K-Nearest Neighbors (KNN) based anomaly detection method with **k = 3**.  
Observations with a distance greater than **35,000** were classified as anomalies.

A total of **6 anomalous points** were identified.

### Key Observations

- All anomalies occur during **holiday-related periods** (late November and end-of-year promotions)
- Most belong to **Department 72.0**
- Concentrated in a small number of stores (Store 10, 14, 35)

| Date        | IsHoliday | Store | Dept | Type | Size   | Month | Week | 
|-------------|-----------|-------|------|------|--------|-------|------|
| 2010-11-26  | 1         | 10    | 72.0 | 2    | 126512 | 11    | 47   |
| 2011-11-25  | 1         | 10    | 72.0 | 2    | 126512 | 11    | 47   |
| 2010-12-30  | 1         | 10    | 72.0 | 2    | 126512 | 12    | 52   |
| 2010-11-26  | 1         | 14    | 72.0 | 3    | 200898 | 11    | 47   |
| 2010-11-26  | 1         | 35    | 72.0 | 2    | 103681 | 11    | 47   |
| 2010-11-25  | 1         | 35    | 72.0 | 2    | 103681 | 11    | 47   |


<p align="center">
  <img src="images/KNN/knn_anomaly.png">
</p>

<p align="center">
  <em>Anomaly </em>
</p>


The detected anomalies correspond to **extreme sales spikes during holiday seasons**, particularly Black Friday and end-of-year promotions.

However, these are not necessarily “true anomalies” in a business sense. Instead, they reflect:

- Strong seasonal demand effects
- Department-specific sensitivity (Dept 72.0)
- Holiday-driven structural shifts in consumer behavior

### Limitations
This method is unable to detect clusters of anomalies. For example, if a small group of outliers (e.g., three points) are very close to each other, they may not be identified as anomalies because they appear similar in the local neighborhood structure.


## Isolation Forest
We applied the Isolation Forest algorithm with an anomaly ratio of **0.00008**, resulting in **33 detected anomalies**.

Most anomalies are concentrated on **2012-02-03**, driven mainly by:

- `MarkDown1`
- `MarkDown4`

<p align="center">
  <img src="images/IsolationForest/iforest_markdown1_anomaly.png">
</p>

<p align="center">
  <em>Anomaly on MarkDown1 </em>
</p>

<p align="center">
  <img src="images/IsolationForest/iforest_markdown4_anomaly.png">
</p>

<p align="center">
  <em>Anomaly on MarkDown4 </em>
</p>

Isolation Forest identifies anomalies based on **how easily a point can be isolated in feature space**, making it suitable for high-dimensional tabular data.

In this case:

- Anomalies are strongly influenced by **promotional markdown features**
- Suggests possible **promotion-driven outliers or reporting irregularities**
- Concentration on a single date indicates a **systematic event rather than random noise**