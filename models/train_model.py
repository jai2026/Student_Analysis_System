import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# -----------------------------
# LOAD DATASET
# -----------------------------
df = pd.read_csv("data/xAPI-Edu-Data.csv")

# -----------------------------
# SELECT IMPORTANT FEATURES
# -----------------------------
features = [
    "raisedhands",
    "VisITedResources",
    "AnnouncementsView",
    "Discussion",
    "StudentAbsenceDays"
]

df = df[features]

# Convert categorical to numeric
df["StudentAbsenceDays"] = df["StudentAbsenceDays"].map({
    "Under-7": 0,
    "Above-7": 1
})

# -----------------------------
# SCALE DATA
# -----------------------------
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)

# -----------------------------
# TRAIN KMEANS MODEL
# -----------------------------
kmeans = KMeans(n_clusters=4, random_state=42)
kmeans.fit(scaled_data)

# -----------------------------
# SAVE MODEL + SCALER
# -----------------------------
with open("models/kmeans_model.pkl", "wb") as f:
    pickle.dump(kmeans, f)

with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("Model trained and saved successfully!")