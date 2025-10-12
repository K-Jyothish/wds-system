# make_test_window.py
import pandas as pd
import json

# Load dataset
df = pd.read_csv("data/combined_3_4.csv")

# Drop columns that are not features
features = df.drop(columns=["DATETIME", "ATT_FLAG"]).values

# Pick 60 rows from an attack region (adjust index if needed)
window = features[10465:10465+60].tolist()

# Pick a normal region (ATT_FLAG == 0)
#normal_index = df[df["ATT_FLAG"] == 0].index[1000]  # pick one normal spot
#window = features[normal_index:normal_index+60].tolist()

# Save as JSON for FastAPI testing
with open("test_window.json", "w") as f:
    json.dump({"window": window}, f)

print("✅ Saved test_window.json")

