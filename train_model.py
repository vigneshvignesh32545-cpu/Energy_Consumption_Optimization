import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("archive/KAG_energydata_complete.csv")

# Convert date
df["date"] = pd.to_datetime(df["date"])
df["hour"] = df["date"].dt.hour
df["month"] = df["date"].dt.month

# Features
X = df[
    [
        "lights",
        "T1",
        "RH_1",
        "T2",
        "RH_2",
        "T3",
        "RH_3",
        "T_out",
        "RH_out",
        "hour",
        "month",
    ]
]

# Target
y = df["Appliances"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Optimized Random Forest
model = RandomForestRegressor(
    n_estimators=20,   # Reduced from 100 to 20
    max_depth=10,      # Limit tree depth
    random_state=42,
    n_jobs=-1          # Use all CPU cores
)

# Train
model.fit(X_train, y_train)

# Save model
with open("model.pkl", "wb") as f:
    joblib.dump(model, f)

print("✅ Model saved successfully!")