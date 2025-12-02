from data_load import load_data
from model_train import train_model
from evaluate import evaluate_model
from interpret import model_importance, perm_importance, pdp_ice
from sklearn.model_selection import train_test_split

def main():
    # Load data
    X, y = load_data("data/raw/data.csv")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Train model
    model = train_model(X_train, y_train)

    # Evaluate
    metrics = evaluate_model(model, X_test, y_test)
    print("Metrics:", metrics)

    # Interpretability
    feature_names = X.columns
    model_importance(model, feature_names)
    perm_importance(model, X_test, y_test, feature_names)
    pdp_ice(model, X_test, features=[feature_names[0], feature_names[1]])

if __name__ == "__main__":
    main()
