import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from pathlib import Path
import numpy as np

# Directory to save figures
FIG_DIR = Path(__file__).parents[1] / "figures"
FIG_DIR.mkdir(exist_ok=True)

def model_importance(pipeline, feature_names):
    """
    Plot model feature importance for models that have feature_importances_.
    """
    model = pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
        idx = np.argsort(imp)[::-1]

        plt.figure(figsize=(8, 5))
        plt.barh(np.array(feature_names)[idx], imp[idx])
        plt.title("Model Feature Importance")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "model_feature_importance.png")
        plt.show()
        plt.close()

def perm_importance(pipeline, X_test, y_test, feature_names):
    """
    Plot permutation importance.
    """
    r = permutation_importance(pipeline, X_test, y_test, n_repeats=20, random_state=42)
    idx = np.argsort(r.importances_mean)[::-1]

    # Correctly index per-feature importances
    plt.figure(figsize=(8, 6))
    plt.boxplot([r.importances[i] for i in idx], labels=np.array(feature_names)[idx], vert=False)
    plt.title("Permutation Importance")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "permutation_importance.png")
    plt.show()
    plt.close()

def pdp_ice(pipeline, X_test, features):
    """
    Plot partial dependence plots (PDP) and individual conditional expectation (ICE) plots.
    """
    PartialDependenceDisplay.from_estimator(pipeline, X_test, features, kind="both")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "pdp_ice.png")
    plt.show()
    plt.close()
