# app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(page_title="Stress Detection Dashboard", layout="wide")
st.title("Stress Level Detection + Interactive Dashboard")

# -----------------------------
# Load Datasets
# -----------------------------
@st.cache_data
def load_datasets():
    df_stress = pd.read_csv("extended_stress_detection_data.csv")
    df_mental = pd.read_csv("Mental_Health_Lifestyle_Dataset.csv")
    df_sleep = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")
    df_wellbeing = pd.read_csv("Wellbeing_and_lifestyle_data_Kaggle.csv")
    return df_stress, df_mental, df_sleep, df_wellbeing

df_stress, df_mental, df_sleep, df_wellbeing = load_datasets()
st.success("Datasets loaded successfully!")

# -----------------------------
# Preprocess Stress Dataset
# -----------------------------
num_cols = df_stress.select_dtypes(include='number').columns
df_stress[num_cols] = df_stress[num_cols].fillna(df_stress[num_cols].median())

cat_cols = df_stress.select_dtypes(include='object').columns
le_dict = {}
for col in cat_cols:
    df_stress[col] = df_stress[col].fillna(df_stress[col].mode()[0])
    le = LabelEncoder()
    df_stress[col] = le.fit_transform(df_stress[col])
    le_dict[col] = le

X = df_stress.drop("Stress_Detection", axis=1)
y = df_stress["Stress_Detection"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_scaled, y)

feature_importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values(by='Importance', ascending=False)

# -----------------------------
# Tabs for dashboard
# -----------------------------
tab1, tab2, tab3, tab4 = st.tabs(["Stress Prediction", "Stress Analytics", "Model Evaluation", "Multi-Dataset Analytics"])

# -----------------------------
# Tab 1: Stress Prediction
# -----------------------------
with tab1:
    st.subheader("Predict Your Stress Level")
    user_input = {}
    for col in X.columns:
        if col in cat_cols:
            classes = le_dict[col].classes_
            val = st.selectbox(f"{col}", options=list(classes))
            val_encoded = le_dict[col].transform([val])[0]
            user_input[col] = val_encoded
        else:
            min_val = float(df_stress[col].min())
            max_val = float(df_stress[col].max())
            mean_val = float(df_stress[col].median())
            val = st.slider(f"{col}", min_value=min_val, max_value=max_val, value=mean_val)
            user_input[col] = val

    input_df = pd.DataFrame([user_input])
    input_scaled = scaler.transform(input_df)
    predicted_stress = rf_model.predict(input_scaled)

    if 'Stress_Detection' in le_dict:
        target_le = le_dict['Stress_Detection']
        predicted_label = target_le.inverse_transform(predicted_stress)
    else:
        predicted_label = predicted_stress

    st.success(f"Predicted Stress Level: {predicted_label[0]}")

# -----------------------------
# Tab 2: Stress Dataset Analytics
# -----------------------------
with tab2:
    st.subheader("Stress Dataset Sample")
    st.dataframe(df_stress.head(10))

    st.subheader("Stress Level Distribution")
    st.bar_chart(df_stress["Stress_Detection"].value_counts())

    st.subheader("Feature Importance")
    st.bar_chart(feature_importance_df.set_index('Feature'))

    st.subheader("Correlation Matrix")
    fig, ax = plt.subplots(figsize=(10,8))
    sns.heatmap(df_stress.corr(), annot=True, cmap='coolwarm', ax=ax)
    st.pyplot(fig)

# -----------------------------
# Tab 3: Model Evaluation
# -----------------------------
with tab3:
    st.subheader("Random Forest Model Evaluation")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    rf_eval_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_eval_model.fit(X_train_scaled, y_train)
    y_pred = rf_eval_model.predict(X_test_scaled)

    st.text("Classification Report")
    st.text(classification_report(y_test, y_pred))

    st.text("Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    fig_cm, ax_cm = plt.subplots(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=np.unique(y), yticklabels=np.unique(y), ax=ax_cm)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    st.pyplot(fig_cm)

# -----------------------------
# Tab 4: Multi-Dataset Analytics
# -----------------------------
with tab4:
    st.subheader("Sleep & Lifestyle Dataset")
    st.dataframe(df_sleep.head(10))
    st.bar_chart(df_sleep.select_dtypes(include='number').mean())

    st.subheader("Mental Health in Tech Survey")
    st.dataframe(df_mental.head(10))
    st.bar_chart(df_mental.select_dtypes(include='number').mean())

    st.subheader("Wellbeing and Lifestyle Dataset")
    st.dataframe(df_wellbeing.head(10))
    st.bar_chart(df_wellbeing.select_dtypes(include='number').mean())

    st.info("You can explore correlations and averages across all datasets interactively!")
