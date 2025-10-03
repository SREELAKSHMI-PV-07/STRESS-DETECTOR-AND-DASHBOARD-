# Stress Detection & Analytics Dashboard

[![Python](https://img.shields.io/badge/Python-3.10-blue?style=flat-square)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-v1.30-orange?style=flat-square)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)
[![GitHub Repo Size](https://img.shields.io/github/repo-size/yourusername/Stress-Dashboard?style=flat-square)](https://github.com/yourusername/Stress-Dashboard)
[![GitHub Last Commit](https://img.shields.io/github/last-commit/yourusername/Stress-Dashboard?style=flat-square)](https://github.com/yourusername/Stress-Dashboard)

---

## Overview

This project is a **Stress Level Detection System** combined with an **interactive analytics dashboard**.  

It predicts stress levels (**Low, Medium, High**) based on lifestyle, sleep, and workplace factors, and provides **visual insights** using multiple datasets.  

Built with **Python, Streamlit, and Scikit-learn**, it combines **predictive modeling** and **Tableau-style interactive visualizations** in a single dashboard.

---

## Features

- **Stress Prediction:** Enter your lifestyle/work inputs to predict stress level.  
- **Stress Dataset Analytics:** Visualize stress distributions, feature importance, and correlation heatmaps.  
- **Model Evaluation:** Confusion matrix and classification report for Random Forest model.  
- **Multi-Dataset Analytics:** Explore Sleep, Mental Health, and Wellbeing datasets.  
- **Interactive Dashboard:** Tabs and filters for dynamic data exploration.  

---

## Screenshots

> *Replace the placeholders with actual screenshots from your Streamlit dashboard.*

| Stress Prediction | Feature Importance |
|------------------|-----------------|
| ![Prediction](screenshots/prediction.png) | ![Feature Importance](screenshots/feature_importance.png) |

| Correlation Heatmap | Confusion Matrix |
|-------------------|----------------|
| ![Correlation](screenshots/correlation.png) | ![Confusion](screenshots/confusion.png) |

| Multi-Dataset Analytics |
|------------------------|
| ![Multi-Dataset](screenshots/multi_dataset.png) |

---

## Datasets

The repository contains 4 datasets:

1. `extended_stress_detection_data.csv` – Main stress dataset for ML prediction  
2. `Mental_Health_Lifestyle_Dataset.csv` – Workplace stress & mental health survey  
3. `Sleep_health_and_lifestyle_dataset.csv` – Sleep patterns and lifestyle factors  
4. `Wellbeing_and_lifestyle_data_Kaggle.csv` – General wellbeing metrics  

> All datasets are anonymized and used for educational purposes.

---

## Installation

1. **Clone the repository**:

```bash
git clone https://github.com/yourusername/Stress-Dashboard.git
cd Stress-Dashboard
