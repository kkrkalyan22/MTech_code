import pandas as pd
import xgboost as xgb
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from data_sim import generate_propulsion_data

FEATURES = [
    "chamber_pressure_bar",
    "lox_inlet_temp_k",
    "fuel_flow_rate_kgs",
    "turbopump_vib_mms",
    "valve_position_pct",
]


def train():
    df = generate_propulsion_data(n_samples=3000, seed=42)
    X = df[FEATURES]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print(classification_report(y_test, preds, target_names=["Normal", "Abnormal"]))

    model.save_model("eai_isro_xgb.json")
    test_df = df.loc[X_test.index].reset_index(drop=True)
    test_df.to_csv("test_telemetry.csv", index=False)
    print("Saved model (eai_isro_xgb.json) and test_telemetry.csv")


if __name__ == "__main__":
    train()
