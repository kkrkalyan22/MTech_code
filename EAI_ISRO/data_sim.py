import numpy as np
import pandas as pd


def generate_propulsion_data(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Nominal operating baselines (liquid rocket engine ground test)
    data = pd.DataFrame({
        "chamber_pressure_bar": rng.normal(52.0, 0.6, n_samples),
        "lox_inlet_temp_k": rng.normal(90.5, 0.5, n_samples),
        "fuel_flow_rate_kgs": rng.normal(42.0, 0.4, n_samples),
        "turbopump_vib_mms": rng.normal(2.2, 0.3, n_samples),
        "valve_position_pct": rng.normal(100.0, 0.2, n_samples),
    })

    # Labels: 0 = Normal, 1 = Abnormal
    data["label"] = 0
    data["fault_type"] = "Normal"

    # Inject Fault 1: Turbopump Cavitation / Fuel Feed Drop (~10% of samples)
    idx_cav = rng.choice(n_samples, size=int(n_samples * 0.10), replace=False)
    data.loc[idx_cav, "chamber_pressure_bar"] -= rng.uniform(5.0, 9.0, len(idx_cav))
    data.loc[idx_cav, "fuel_flow_rate_kgs"] -= rng.uniform(4.0, 7.0, len(idx_cav))
    data.loc[idx_cav, "turbopump_vib_mms"] += rng.uniform(4.0, 6.5, len(idx_cav))
    data.loc[idx_cav, "label"] = 1
    data.loc[idx_cav, "fault_type"] = "Turbopump Cavitation"

    # Inject Fault 2: LOX Thermal Drift (~7% of remaining samples)
    remaining = data.index[data["label"] == 0]
    idx_lox = rng.choice(remaining, size=int(n_samples * 0.07), replace=False)
    data.loc[idx_lox, "lox_inlet_temp_k"] += rng.uniform(6.0, 12.0, len(idx_lox))
    data.loc[idx_lox, "chamber_pressure_bar"] -= rng.uniform(1.5, 3.0, len(idx_lox))
    data.loc[idx_lox, "label"] = 1
    data.loc[idx_lox, "fault_type"] = "LOX Thermal Drift"

    # Inject Fault 3: Valve Lag (~5% of remaining samples)
    remaining = data.index[data["label"] == 0]
    idx_valve = rng.choice(remaining, size=int(n_samples * 0.05), replace=False)
    data.loc[idx_valve, "valve_position_pct"] -= rng.uniform(12.0, 25.0, len(idx_valve))
    data.loc[idx_valve, "fuel_flow_rate_kgs"] -= rng.uniform(3.0, 6.0, len(idx_valve))
    data.loc[idx_valve, "label"] = 1
    data.loc[idx_valve, "fault_type"] = "Valve Lag"

    return data.round(3)


if __name__ == "__main__":
    df = generate_propulsion_data()
    df.to_csv("propulsion_telemetry.csv", index=False)
    print("Saved propulsion_telemetry.csv | Shape:", df.shape)
    print(df["fault_type"].value_counts())
