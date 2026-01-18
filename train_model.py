import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# ✅ Step 1: Load your CSV file
df = pd.read_csv('simple_hand_gesture_dataset.csv')  # If it's in same folder

# ✅ Step 2: Split into features and labels
X = df.drop('label', axis=1)
y = df['label']

# ✅ Step 3: Train a RandomForest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# ✅ Step 4: Save the trained model
joblib.dump(model, 'sign_language_model.pkl')
print("✅ Model trained and saved as 'sign_language_model.pkl'")
