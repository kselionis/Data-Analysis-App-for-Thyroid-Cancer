# Data Analysis App for Thyroid Cancer

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

An interactive **Streamlit** web app for exploring a thyroid cancer clinical dataset with machine learning: upload data, train clustering and classification models, and visualise the results in 2D.

Built as a team project for the *Software Technology* course at the Department of Informatics, Ionian University. The project report is included: [`Data Analysis App for Thyroid Cancer.pdf`](Data%20Analysis%20App%20for%20Thyroid%20Cancer.pdf).

## Features

- **Data upload & preview**: load any CSV/TXT dataset and inspect it in the browser
- **Classification**: K-Nearest Neighbours and Logistic Regression with accuracy metrics
- **Clustering**: K-Means and Spectral Clustering
- **Dimensionality reduction**: 2D visualisation with PCA and t-SNE
- **Exploratory data analysis (EDA)** plots
- **Dockerised** for one-command deployment

## Dataset

`Thyroid_Diff.csv` contains 383 patient records with 17 clinical attributes (age, gender, smoking history, pathology, TNM staging, risk, treatment response) and a `Recurred` target column. It corresponds to the public *Differentiated Thyroid Cancer Recurrence* dataset from the UCI Machine Learning Repository.

## Getting started

### Run locally

```bash
git clone https://github.com/kselionis/Data-Analysis-App-for-Thyroid-Cancer.git
cd Data-Analysis-App-for-Thyroid-Cancer
pip install -r requirements.txt
streamlit run app.py
```

Then open <http://localhost:8501>.

### Run with Docker

```bash
docker build -t thyroid-app .
docker run -p 8501:8501 thyroid-app
```

## Tech stack

Python · Streamlit · pandas · scikit-learn · matplotlib · Docker

## Team

| Member | Contribution |
|--------|--------------|
| **Konstantinos Selionis** | ML integration (K-Means, Spectral Clustering, classifiers, accuracy metrics) and 2D visualisation |
| Iosif Mourikis | UI design and layout, EDA plots, Info tab |
| Panagiotis Tzounis | Data upload and preview, PCA and t-SNE integration |
