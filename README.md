# Used Car Price Prediction using Gradient Boosting Regressor

An end-to-end **supervised machine learning regression project** that predicts the selling price of a used car from its characteristics using Scikit-learn's Gradient Boosting Regressor.

The project includes data cleaning, exploratory data analysis (EDA), categorical feature encoding, model training and validation, evaluation, feature importance, sample prediction and model export.

## Problem Statement

Used car prices depend on several characteristics, including brand, model, vehicle age, distance driven, fuel type, transmission and engine specifications. Manually estimating a reasonable selling price can be difficult because these features interact in complex ways.

The objective is to build a regression model that learns these relationships from historical car data and predicts a continuous selling price for unseen input profiles.

## Project Overview

| Item | Description |
|---|---|
| Machine learning type | Supervised learning |
| Problem type | Regression |
| Algorithm | Scikit-learn GradientBoostingRegressor |
| Target variable | `selling_price` |
| Evaluation metrics | MAE, RMSE and R² |

## Dataset

The notebook uses the supplied CarDekho CSV, `cardekho_imputated(1).csv`.

| Dataset detail | Value |
|---|---:|
| Original records | 15,411 |
| Original columns | 14 |
| Missing values in supplied CSV | 0 |
| Duplicate records removed after excluding redundant columns | 167 |
| Invalid zero-seat records | 2 |
| Records after cleaning | 15,244 |
| Unique input-profile groups | 13,995 |
| Original model input features | 11 |
| Encoded features in final model | 163 |
| Full training records | 12,183 |
| Independent testing records | 3,061 |

Prices are interpreted in Indian rupees (INR), consistent with the CarDekho dataset convention; the CSV does not explicitly provide currency metadata. One lakh equals ₹100,000.

### Input features

| Feature | Description |
|---|---|
| `brand` | Car manufacturer |
| `model` | Car model |
| `vehicle_age` | Age of the vehicle in years |
| `km_driven` | Distance driven in kilometres |
| `seller_type` | Type of seller |
| `fuel_type` | Fuel type |
| `transmission_type` | Manual or automatic transmission |
| `mileage` | Reported fuel-efficiency value |
| `engine` | Reported engine capacity |
| `max_power` | Reported maximum power |
| `seats` | Seating capacity |
| `selling_price` | Target variable in INR |

The exported row index (`Unnamed: 0`) and redundant `car_name` are excluded from model inputs. Mileage, engine and power values are used as supplied because the CSV does not contain explicit unit metadata.

## Technologies Used

- Python
- Jupyter Notebook
- NumPy and Pandas
- Matplotlib and Seaborn
- Scikit-learn
- Joblib

## Project Workflow

1. **Load and inspect the dataset:** Examine dimensions, data types, distributions and missing values.
2. **Clean the dataset:** Remove the exported index, redundant car name and exact duplicate feature-and-price rows; mark the two zero-seat values as missing.
3. **Perform EDA:** Explore price distribution, age, distance driven, brands, fuel type and numeric correlations.
4. **Split data:** Create an approximately 80/20 group-based train-test split by identical feature profile. Further split training into 9,732 fitting rows and 2,451 validation rows.
5. **Preprocess:** Median-impute numerical inputs and one-hot encode categorical inputs with unknown-category handling. Fit preprocessing on fitting/training data only.
6. **Train Gradient Boosting:** Compare original-price and log-price target modeling and choose the number of trees using validation RMSE in INR.
7. **Refit and evaluate:** Fit the selected pipeline on the full training partition. Compare test performance with the median-price baseline.
8. **Predict and export:** Predict the price of a held-out car and optionally export the preprocessing and model pipeline.

## Gradient Boosting Regressor

Gradient Boosting combines multiple small decision trees. Each new tree is trained to reduce the residual prediction errors left by the previous ensemble. The predictions of all trees are combined to produce a final estimate.

A restricted tree depth, small learning rate, row subsampling and validation-based model selection help control overfitting.

### Model configuration

| Parameter | Value |
|---|---|
| Model | `GradientBoostingRegressor` |
| Loss | Squared error |
| Learning rate | 0.05 |
| Maximum tree depth | 4 |
| Minimum samples per leaf | 4 |
| Row subsampling | 0.85 |
| Maximum candidate boosting rounds | 500 |
| Random state | 42 |
| Selected target mode | Log price |
| Selected number of trees | 499 |

### Validation results

| Candidate | Selected trees | Validation RMSE |
|---|---:|---:|
| Log price | 499 | ₹352,471.82 |
| Original price | 494 | ₹374,718.42 |

The winner is selected by minimum validation RMSE in original price units. The test partition is not used to choose the configuration.

## Model Evaluation

The following results were obtained by executing the notebook on the supplied dataset.

| Model / evaluation split | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---:|---:|---:|
| Median baseline (test) | ₹400,901.05 | ₹1,135,994.37 | -0.0333 |
| Gradient Boosting (train) | ₹87,046.71 | ₹166,933.14 | 0.9595 |
| Gradient Boosting (test) | ₹104,711.43 | ₹572,877.67 | 0.7372 |

### Evaluation metrics

- **MAE (Mean Absolute Error):** The average absolute difference between actual and predicted prices.
- **RMSE (Root Mean Squared Error):** Measures prediction error while penalizing larger errors more heavily.
- **R² (Coefficient of Determination):** Evaluates how much variation is explained relative to the mean-price reference. It is not classification accuracy.

The model reduces test RMSE by **49.57%** over the median-price baseline and achieves a test R² of **0.7372**. The train-test error gap should be considered when interpreting generalization performance.

### Error analysis by price segment

The threshold is the training-data 90th percentile (₹14,00,000).

| Price segment | Test records | MAE | RMSE |
|---|---:|---:|---:|
| At or below threshold | 2,804 | ₹66,401.24 | ₹98,440.40 |
| Above threshold | 257 | ₹522,694.97 | ₹1,950,170.88 |

A single ₹39.5 million car was substantially underpredicted and accounts for about 83.71% of all squared test error. It was retained in the overall test metrics rather than removed to inflate model performance. The segment analysis explains why the overall RMSE is large despite lower typical absolute errors.

### Feature Importance

The notebook aggregates one-hot categorical feature importances to the original input variables. The most influential features by impurity-based importance in this run include **max_power, vehicle_age, engine, model**. These measures reflect the model's learned split contributions, not causal relationships.

## Visualizations Included

- Selling-price distribution and log-price distribution
- Vehicle age versus selling price
- Distance driven versus selling price
- Brand frequencies and fuel-type price comparison
- Pearson correlation heatmap
- Validation RMSE across boosting rounds
- Median baseline versus Gradient Boosting error comparison
- Actual versus predicted selling prices
- Residual plots and distribution, plus price-segment error analysis
- Feature importance

All of the charts and model outputs are included in the executed notebook.

## Sample Prediction

The notebook predicts a price for a held-out test record:

| Result | Price |
|---|---:|
| Actual selling price | ₹350,000.00 |
| Predicted selling price | ₹280,753.43 |
| Absolute error | ₹69,246.57 |

This is one example, not a substitute for the overall held-out evaluation above.

## Repository Structure

```text
Used-Car-Price-Prediction-Gradient-Boosting/
├── Used_Car_Price_Prediction_Gradient_Boosting.ipynb
├── cardekho_imputated(1).csv
└── README.md
```

The notebook also supports the simplified dataset filename `cardekho_imputated.csv`. Place the CSV in the same directory as the notebook.

## Installation and Usage

### 1. Install the required libraries

```bash
python -m pip install pandas numpy matplotlib seaborn "scikit-learn>=1.2,<2" joblib jupyter
```

The notebook was tested with Python 3.12.16 and Scikit-learn 1.8.0. Minor result differences across library versions may occur.

### 2. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `Used_Car_Price_Prediction_Gradient_Boosting.ipynb` and select **Run All**.

### 3. Model export

When executed, the final export code creates:

- `used_car_gradient_boosting_pipeline.joblib` — fitted preprocessing and regression pipeline, including target transformation when selected.
- `used_car_model_features.json` — input feature schema and prediction conventions.

These are generated outputs, not required inputs. For equivalent inference, select the expected features, convert zero-seat values to missing, predict with the pipeline, and clip negative predictions to zero as demonstrated in the notebook. Only load Joblib files from trusted sources.

## Limitations and Future Improvements

- The supplied data was already imputed, so the original raw-data imputation process cannot be verified.
- No verified vehicle ID is available. Identical input profiles are grouped to reduce leakage, but distinct profiles may still represent the same physical car.
- Rare luxury vehicles and uncommon configurations can have larger errors.
- The model is not evaluated on a chronological future holdout or an external dataset; results may not generalize to new markets or time periods.
- Future work can include group-aware cross-validation, more extensive hyperparameter tuning, recent sales data, verified vehicle IDs, condition/service records, location features, error analysis by market segment, and prediction intervals.

## Conclusion

Gradient Boosting learns nonlinear relationships between used car characteristics and selling price. On the selected independent test partition, the model achieves an R² of **0.7372** and RMSE of **₹572,877.67**, improving substantially on a median-price baseline. This demonstrates its usefulness for the supplied historical dataset, while external validation remains necessary before practical deployment.