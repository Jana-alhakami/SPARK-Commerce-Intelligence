# SPARK – Commerce Intelligence

An AI-powered e-commerce analytics and decision support system developed as a university graduation project.

## Project Overview

SPARK transforms e-commerce data into actionable business insights, helping merchants understand product performance, identify potential causes of underperformance, discover growth opportunities, and make data-driven decisions.

## Key Features

- Data cleaning and preprocessing
- Data quality assessment
- Product performance diagnostics
- KPI and conversion funnel analysis
- Contextual product similarity analysis
- Product bundling opportunities
- Prescriptive analytics and recommendation prioritization
- What-if pricing scenario analysis
- Generative AI-powered Arabic explanations
- Interactive Arabic dashboard

## System Architecture

SPARK is organized into six analytical layers:

| Layer | Component | Description |
|---|---|---|
| Layer 0 | Data Processing | Data cleaning, validation, and preparation |
| Layer 1 | Diagnostics | Product performance and KPI analysis |
| Layer 2 | Similarity | Contextual product comparison |
| Layer 3 | Bundles | Product association and bundling opportunities |
| Layer 4 | Decision Engine | Actionable recommendations and prioritization |
| Layer 5 | GenAI Explainer | Arabic explanations of analytical recommendations |

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- SciPy
- MLxtend
- Streamlit
- Plotly
- Groq API
- Llama 3.3
- Pydantic
- Python-dotenv

## Generative AI Integration

The GenAI layer is designed to explain existing analytical recommendations in Arabic rather than generate independent business decisions.

It includes structured prompts, JSON response validation, caching, and a fallback explanation mechanism.

## Project Structure

```text
SPARK-Commerce-Intelligence/
├── src/
│   ├── layer0_data_processing.py
│   ├── layer1_diagnostics.py
│   ├── layer2_similarity.py
│   ├── layer3_bundles.py
│   ├── layer4_decision_engine.py
│   ├── layer5_genai_explainer.py
│   ├── schemas.py
│   ├── utils.py
│   └── __init__.py
├── app.py
├── config.py
├── run_pipeline.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Running the full analytical pipeline requires compatible, authorized datasets.

## Data Privacy and Confidentiality

The project was developed using e-commerce datasets provided by Salla for academic purposes.

Original datasets, generated analytical outputs, and API credentials are excluded from this repository to protect data privacy and confidentiality.

## Skills Demonstrated

- Data Science
- Data Analytics
- Machine Learning
- Exploratory Data Analysis
- Business Intelligence
- Data Pipeline Development
- Association Rule Mining
- Data Visualization
- Prompt Engineering
- Generative AI Integration
- Decision Support Systems

## Project Type

Academic Graduation Project | Data Science
