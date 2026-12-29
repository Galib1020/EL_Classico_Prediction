https://galibs-el-clasico-predictor.streamlit.app

# EL_Classico_Prediction
# El Clasico Match Prediction

A machine learning project that estimates the result of Barcelona vs Real Madrid matches: home win, draw or away win.

## Dataset
92 competitive matches since 1996 (La Liga, Copa del Rey, Supercopa, Champions League), collected from Wikipedia.

## Steps
1. Data collection
2. Data cleaning and analysis
3. Feature engineering
4. Model training and testing
5. Match prediction

## Results
| Model | Test accuracy |
|---|---|
| Baseline | 47.4% |
| Logistic Regression | 47.4% |
| Decision Tree | 36.8% |
| Random Forest | 36.8% |

## Tools
Python, pandas, matplotlib, scikit-learn, BeautifulSoup, Google Colab

## How to run
Open `EL_Classico_Prediction.ipynb` in Google Colab and select Runtime > Run all.

## Limitations
The dataset is small and has no player or injury information, so predictions are not reliable.
