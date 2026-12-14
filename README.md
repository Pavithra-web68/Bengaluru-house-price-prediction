# Bengaluru House Price Prediction 🏠

A machine learning project that predicts estimated house prices in Bengaluru using Python, Pandas, NumPy, Scikit-learn, Random Forest Regression, and Streamlit.

## 📌 Project Overview

This project predicts the estimated price of a house in Bengaluru based on property details such as location, area type, total square footage, number of bedrooms, and bathrooms.

A **Random Forest Regressor** is used to train the machine learning model. A Streamlit web application provides a simple interface where users can enter property details and receive estimated house prices.

## 🎯 Project Objectives

- Explore and understand real-world housing data.
- Clean and preprocess housing data.
- Perform exploratory data analysis (EDA).
- Build a machine learning model using Random Forest Regression.
- Improve model performance through hyperparameter tuning.
- Analyse prediction errors and feature importance.
- Develop an interactive web application using Streamlit.

## 🛠️ Technologies Used

- **Python** – Programming language
- **Pandas** – Data manipulation and preprocessing
- **NumPy** – Numerical operations
- **Matplotlib** – Data visualization and residual plots
- **Scikit-learn** – Machine learning and model evaluation
- **Random Forest Regressor** – Prediction algorithm
- **Streamlit** – Web application interface
- **Joblib** – Saving and loading the trained model
- **Git and GitHub** – Version control and project hosting

## 📂 Project Structure

```text
house_price_prediction/
│
├── data/
│   └── Bengaluru_House_Data.csv
│
├── app.py
├── house_price_utils.py
├── train_house_price_model.py
├── requirements.txt
├── README.md
└── .gitignore
```

The trained model file `house_price_model.joblib` is generated after running the training script and is ignored by Git.

## 📊 Dataset

The project uses a Bengaluru housing dataset containing information about residential properties.

The original dataset contains **13,320 records and 9 columns**.

Important features include:

- Location
- Area type
- Total square footage
- Number of bedrooms (BHK)
- Number of bathrooms
- House price

The dataset is stored in the `data/` directory.

## ⚙️ Data Cleaning and Preprocessing

The following preprocessing steps are performed:

- Removing duplicate records.
- Handling missing values.
- Converting square footage values and different area units into numerical square feet.
- Extracting the number of bedrooms from the size column.
- Converting numerical columns into appropriate data types.
- Removing invalid or implausible property records.
- Grouping less frequent locations into an "Other" category.

## 🧠 Machine Learning Workflow

1. Load the housing dataset.
2. Explore and analyse the dataset.
3. Clean and preprocess the data.
4. Prepare input features and the target variable.
5. Split the dataset into training and testing sets.
6. Apply preprocessing using Scikit-learn pipelines.
7. Train a Random Forest Regression model.
8. Perform hyperparameter tuning using RandomizedSearchCV.
9. Evaluate the model using MAE and R².
10. Analyse feature importance and prediction errors.
11. Save the trained model using Joblib.
12. Use the saved model in the Streamlit application.

## 📈 Model Performance

The final tuned Random Forest model achieved the following results on the held-out test dataset:

| Evaluation Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 32.85 lakhs |
| R² Score | 0.499 |
| Best Cross-Validation MAE | 33.54 lakhs |
| Baseline MAE | 73.65 lakhs |

**Note:** The R² score indicates that the model explains approximately 49.9% of the variation in house prices on the test dataset. MAE represents the average absolute prediction error in lakhs.

The tuned model reduced MAE by approximately 55.40% compared with the baseline model.

These results are based on the current dataset and test split. Predictions are estimates, not guaranteed market prices.

## 🔍 Model Analysis

The project also includes:

- Price per square foot analysis.
- Outlier investigation using the IQR method.
- Feature importance analysis.
- Actual versus predicted price comparison.
- Residual analysis.
- Prediction error analysis by area type and property size.
- Residual visualization using Matplotlib.

These analyses help understand model behaviour and identify areas for improvement.

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Pavithra-web68/Bengaluru-house-price-prediction.git
```

### 2. Open the project folder

```bash
cd Bengaluru-house-price-prediction
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment on Windows

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install the required packages

```bash
python -m pip install -r requirements.txt
```

## ▶️ How to Run the Project

### Step 1: Train the machine learning model

```bash
python train_house_price_model.py
```

This runs the training and evaluation process and saves the trained model as `house_price_model.joblib`.

### Step 2: Start the Streamlit application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal to use the application.

## 🌱 Learning Outcomes

Through this project, I gained practical experience in:

- Python programming and data manipulation.
- Data cleaning and preprocessing.
- Exploratory data analysis.
- Supervised machine learning.
- Random Forest Regression.
- Hyperparameter tuning.
- Model evaluation using regression metrics.
- Feature importance and residual analysis.
- Building interactive applications using Streamlit.
- Managing projects using Git and GitHub.

## 🔮 Future Improvements

- Experiment with additional regression algorithms.
- Improve feature engineering and data quality.
- Explore additional property-related features.
- Improve prediction performance.
- Deploy the application online.

## 👩‍💻 Author

**Pavithra Daddali**

GitHub: [Pavithra-web68](https://github.com/Pavithra-web68)

---

⭐ If you find this project useful, consider giving the repository a star.