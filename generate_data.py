import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# Major Coimbatore bus hubs with baseline capacity multipliers
STOPS = {
    "Gandhipuram Central": 1.4,
    "Ukkadam Bus Stand": 1.3,
    "Peelamedu (PSG Tech)": 1.1,
    "RS Puram": 0.9,
    "Singanallur": 1.0,
}


def generate_dataset(days=30):
    np.random.seed(42)
    records = []

    for day in range(days):
        is_weekend = 1 if (day % 7) in [5, 6] else 0
        for hour in range(6, 23):  # 6 AM to 10 PM service hours
            for stop_id, (stop_name, multiplier) in enumerate(STOPS.items()):
                # Model Coimbatore morning (8-10 AM) and evening (5-8 PM) rush hours
                if 8 <= hour <= 10:
                    base_crowd = 28 if not is_weekend else 14
                elif 17 <= hour <= 20:
                    base_crowd = 34 if not is_weekend else 22
                elif 12 <= hour <= 15:
                    base_crowd = 15
                else:
                    base_crowd = 8

                current_count = max(
                    1, int(np.random.normal(base_crowd * multiplier, 4))
                )

                # Simulate passenger count 30 minutes later
                next_hour_trend = (
                    1.2
                    if hour in [7, 8, 16, 17, 18]
                    else (0.8 if hour in [10, 20, 21] else 1.0)
                )
                future_count_30m = max(
                    1,
                    int(
                        current_count * next_hour_trend
                        + np.random.normal(0, 2)
                    ),
                )

                records.append({
                    "stop_id": stop_id,
                    "stop_name": stop_name,
                    "hour": hour,
                    "is_weekend": is_weekend,
                    "current_count": current_count,
                    "future_count_30m": future_count_30m,
                })

    df = pd.DataFrame(records)
    df.to_csv("coimbatore_transit_data.csv", index=False)
    print(
        f"✅ Saved {len(df)} records to coimbatore_transit_data.csv"
    )
    return df


def train_model(df):
    X = df[["stop_id", "hour", "is_weekend", "current_count"]]
    y = df["future_count_30m"]

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)

    joblib.dump(model, "crowd_predictor.pkl")
    print("✅ Trained and saved forecasting model to crowd_predictor.pkl")


if __name__ == "__main__":
    data = generate_dataset()
    train_model(data)