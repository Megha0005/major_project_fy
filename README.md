# Network Traffic Anomaly Detection & False Positive Reduction

A machine learning project for identifying suspicious network traffic and reducing false positives through a multi-stage detection pipeline. The project includes a Streamlit dashboard for monitoring traffic, reviewing model predictions, comparing algorithms, and analyzing attack categories.

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Objectives](#objectives)
- [System Architecture](#system-architecture)
- [Detection Pipeline](#detection-pipeline)
- [Dashboard Features](#dashboard-features)
- [Technologies Used](#technologies-used)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Run the Dashboard](#run-the-dashboard)
- [Model Evaluation](#model-evaluation)
- [Results](#results)
- [Troubleshooting](#troubleshooting)
- [Future Improvements](#future-improvements)
- [Git Workflow](#git-workflow)
- [Repository](#repository)

## Project Overview

Network monitoring systems generate large volumes of traffic data. Identifying unusual activity is important, but a detector that flags too much normal traffic can overwhelm analysts with false alarms.

This project addresses that problem by separating anomaly detection from false-positive filtering. An initial model identifies potentially unusual traffic windows. A second model reviews those flagged windows to reduce false alarms. A final classification stage supports further analysis of the traffic.

The Streamlit dashboard brings predictions, monitoring views, and model evaluation into one interface.

## Problem Statement

A single anomaly detector may flag legitimate network activity as suspicious. These false positives create two problems:

- Analysts spend time investigating normal traffic.
- Frequent false alarms can make genuine alerts harder to prioritize.

The goal is to reduce false positives while retaining as many actual attack detections as possible.

## Objectives

- Detect unusual network traffic using machine learning.
- Reduce false positives through a dedicated filtering stage.
- Compare multiple anomaly detection approaches.
- Evaluate detection quality using precision, recall, and false-positive rate.
- Visualize traffic predictions and attack categories in a dashboard.
- Keep datasets, trained models, notebooks, and application code organized.

## System Architecture

```text
Network Traffic Data
        |
        v
Feature Preparation
        |
        v
Stage 1: Isolation Forest
        |
        | Flagged traffic windows
        v
Stage 2: Random Forest Filter
        |
        | Retained suspicious windows
        v
Stage 3: Classification
        |
        v
Streamlit Dashboard
```

### Stage 1 — Anomaly Detection

Isolation Forest identifies traffic windows that differ from typical patterns. Its anomaly scores help determine which windows should move to the next stage.

### Stage 2 — False Positive Reduction

A Random Forest filter reviews the windows flagged in Stage 1. Its purpose is to remove likely false alarms without discarding too many genuine detections.

### Stage 3 — Classification

The classification stage supports more detailed analysis of retained traffic. Models used in the project include Random Forest, XGBoost, LightGBM, and a shallow neural network.

## Dashboard Features

| View | Purpose |
|---|---|
| Home | Overview of traffic windows, attacks, normal traffic, and features |
| Replay Monitor | Review traffic predictions in a replay-style view |
| Live Monitor | Monitor traffic through the dashboard's live-monitoring view |
| Comparative Analysis | Compare detection approaches |
| Model Performance | Review evaluation metrics |
| Attack Category | Explore predictions by attack category |

Live monitoring depends on the input source and configuration available in the local environment.

## Technologies Used

| Technology | Role |
|---|---|
| Python | Core application and machine learning code |
| Streamlit | Interactive dashboard |
| Isolation Forest | Initial anomaly detection |
| Random Forest | False-positive filtering and classification |
| XGBoost | Classification and model comparison |
| LightGBM | Classification and model comparison |
| Shallow Neural Network | Classification experiments |
| Jupyter Notebook | Data exploration and experiments |
| Git and GitHub | Version control and project hosting |

## Project Structure

```text
network-traffic-anomaly-analysis-main/
├── .streamlit/          # Streamlit configuration
├── dataset/
│   └── processed/       # Processed traffic data
├── figures/             # Charts and visual outputs
├── models/              # Trained model artifacts
├── notebooks/           # Exploration and experiments
├── pages/               # Dashboard pages
├── scripts/             # Supporting scripts
├── .gitignore           # Git exclusions
├── Home.py              # Streamlit entry point
├── README.md            # Project documentation
└── requirements.txt     # Python dependencies
```

## Getting Started

### Prerequisites

Install:

- Python 3
- Git
- A terminal or PowerShell

Use a Python version compatible with the packages in `requirements.txt`.

Check your installation:

```powershell
python --version
git --version
```

### 1. Clone the Repository

```powershell
git clone https://github.com/Megha0005/major_project_fy.git
cd major_project_fy
cd network-traffic-anomaly-analysis-main
```

Run the remaining commands from the folder containing `Home.py` and `requirements.txt`.

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Check Data and Models

Before starting the dashboard:

1. Check that the required processed data is present in `dataset/processed/`.
2. Check that the model files referenced by the application are present in `models/`.
3. If a file is missing, check the relevant scripts and notebooks for the expected filename and preparation steps.
4. Run the application from the project folder so relative paths resolve correctly.

## Run the Dashboard

From the folder containing `Home.py`, run:

```powershell
python -m streamlit run Home.py
```

Streamlit will print a local URL in the terminal. Open that URL in your browser.

To stop the dashboard, press `Ctrl + C`.

## Model Evaluation

The pipeline should be evaluated on both detection quality and false-alarm reduction.

| Metric | Meaning |
|---|---|
| Precision | Of the windows flagged as attacks, the fraction that are actual attacks |
| Recall | Of the actual attack windows, the fraction detected |
| F1-score | A combined measure of precision and recall |
| False-positive rate | Of the normal windows, the fraction incorrectly flagged |
| FP reduction | The reduction in false positives after filtering compared with the initial detector |

### Baseline Comparisons

The project includes comparisons with approaches such as:

- Isolation Forest
- Local Outlier Factor (LOF)
- Autoencoder

When comparing models, use the same evaluation data and clearly distinguish the initial detector's results from the final pipeline's results.

## Results

A reported evaluation of the project recorded:

| Measure | Reported result |
|---|---:|
| Stage 1 recall | Approximately 97% |
| Stage 2 false-positive reduction | 88.6% |
| Final false-positive rate | Below 3% |

These figures describe a project evaluation, not a guarantee for new network traffic. Results can change with the dataset, split, thresholds, and model versions.

## Troubleshooting

### Streamlit Is Not Recognized

Activate the virtual environment and install the dependencies:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run Home.py
```

### PowerShell Blocks Virtual Environment Activation

You can run the environment's Python directly without activating it:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run Home.py
```

### Dataset or Model File Not Found

- Check that you are in the folder containing `Home.py`.
- Compare the missing path in the error with the files in `dataset/` or `models/`.
- Check the relevant script for data preparation or model-loading instructions.

### Port Already in Use

Start Streamlit on another port:

```powershell
python -m streamlit run Home.py --server.port 8502
```

### Model Loading Error

Check whether the installed library versions match those used to train and save the model. Only load model files from trusted sources.

## Future Improvements

- Add automated tests for data preparation and prediction.
- Track model versions and evaluation settings.
- Monitor changes in traffic patterns over time.
- Add alert explanations to help analysts review predictions.
- Improve deployment and configuration documentation.
- Add a CI workflow for dependency installation and tests.

## Git Workflow

To upload changes from the repository root:

```powershell
git status
git add .
git diff --cached --stat
git commit -m "Update network anomaly detection project"
git push
```

Before committing, check that local environments, credentials, and sensitive network data are not staged.

## Repository

[View the project on GitHub](https://github.com/Megha0005/major_project_fy/tree/main/network-traffic-anomaly-analysis-main)
