import argparse
import json
import joblib
import numpy as np

FEATURE_NAMES = ['alcohol', 'malic_acid', 'ash', 'alcalinity_of_ash', 'magnesium', 'total_phenols', 'flavanoids', 'nonflavanoid_phenols', 'proanthocyanins', 'color_intensity', 'hue', 'od280/od315_of_diluted_wines', 'proline']
CLASS_NAMES = [np.str_('class_0'), np.str_('class_1'), np.str_('class_2')]

def predict(values, model_path="model.joblib"):
    if len(values) != 13:
        raise ValueError(f"Expected exactly 13 values, received {len(values)}.")
    try:
        row = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        raise TypeError("All 13 measurements must be numeric.")
    if row.shape != (13,) or not np.isfinite(row).all():
        raise ValueError("Input must contain 13 finite numeric values.")

    model = joblib.load(model_path)
    row = row.reshape(1, -1)
    class_id = int(model.predict(row)[0])
    result = {
        "cultivar_id": class_id,
        "cultivar_name": CLASS_NAMES[class_id]
    }
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(row)[0]
        result["class_probabilities"] = {
            CLASS_NAMES[int(label)]: float(prob)
            for label, prob in zip(model.classes_, probabilities)
        }
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict a wine cultivar from 13 chemical measurements."
    )
    parser.add_argument("values", nargs=13, type=float,
                        help="13 values in the documented feature order.")
    parser.add_argument("--model", default="model.joblib")
    args = parser.parse_args()
    print(json.dumps(predict(args.values, args.model), indent=2))
