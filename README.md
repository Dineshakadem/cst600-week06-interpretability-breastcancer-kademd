# CST600 Week 06 - Interpretability Breast Cancer Project

## Project Overview
This project demonstrates **model training and interpretability** for the Breast Cancer Wisconsin (Diagnostic) dataset. The goal is to classify tumors as **malignant (M)** or **benign (B)** using a machine learning pipeline and analyze feature importance with various interpretability techniques.

---

## Dataset

- **Name:** Breast Cancer Wisconsin (Diagnostic) Data
- **Source:** [Kaggle](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data)
- **Size:** 125.2 KB
- **Description:** The dataset contains 569 samples with 32 columns. Important columns include:
  - `diagnosis`: Target variable (M = malignant, B = benign)
  - `radius_mean`, `texture_mean`, `perimeter_mean`, `area_mean`, `smoothness_mean`, etc.: Features describing tumor characteristics

---

## Project Structure

cst600-week06-interpretability-breastcancer-kademd/
│
├── data/
│ └── raw/
│ └── data.csv # Raw dataset
│
├── figures/ # Generated plots (feature importance, PDP, ICE)
│
├── src/
│ ├── data_load.py # Dataset loading and cleaning
│ ├── model_train.py # Model pipeline creation and training
│ ├── evaluate.py # Model evaluation metrics
│ ├── interpret.py # Interpretability functions (feature importance, permutation importance, PDP/ICE)
│ └── main.py # Main script to run the project
│
├── .gitignore # Ignores virtual environment and unnecessary files
├── requirements.txt # Python dependencies
└── README.md # Project documentation


---

## Setup Instructions

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd cst600-week06-interpretability-breastcancer-kademd
2. Create a virtual environment:
python -m venv .venv
3. Activate the virtual environment:
Windows:
.venv\Scripts\activate
Mac/Linux:
source .venv/bin/activate
4. Install dependencies:
pip install -r requirements.txt
Download the dataset from Kaggle and place it in:
data/raw/data.csv
Usage
Run the main script to train the model, evaluate performance, and generate interpretability plots:
python src/main.py
Sample Output
Model Metrics
Metrics: {
    'accuracy': 0.9737,
    'precision': 1.0,
    'recall': 0.9286,
    'f1': 0.9630,
    'roc_auc': 0.9929,
    'confusion_matrix': [[72, 0], [3, 39]]
}
Generated Figures
1. Model Feature Importance: figures/model_feature_importance.png

2. Permutation Importance: figures/permutation_importance.png

3. Partial Dependence & ICE Plots: figures/pdp_ice.png

These plots provide insights into which features influence the model’s predictions and how each feature affects the predicted probability of malignancy.

Evaluation Metrics
1. Accuracy: Correct predictions / Total predictions

2. Precision: True positives / (True positives + False positives)

3. Recall: True positives / (True positives + False negatives)

4. F1-score: Harmonic mean of precision and recall

5. ROC-AUC: Area under the ROC curve

Interpretability Techniques
1. Model Feature Importance: Shows which features the trained model uses most.

2. Permutation Importance: Measures decrease in model performance when a feature's values are randomly shuffled.

3. Partial Dependence & ICE Plots: Visualizes the marginal effect of features on the predicted outcome.

Dependencies
- pandas

- numpy

- scikit-learn

- matplotlib

