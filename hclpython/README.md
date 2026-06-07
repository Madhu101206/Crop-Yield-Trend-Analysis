# 🌾 Crop Yield Trend Analysis

A professional **agricultural analytics dashboard** built with Python and Streamlit. Upload crop production datasets (CSV/Excel) and automatically generate yield analysis, regional productivity insights, seasonal trends, ML predictions, and downloadable reports.

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ Features

| Category | Features |
|----------|----------|
| **Data Upload** | CSV & Excel support, auto-preview, dataset statistics |
| **Column Detection** | Intelligent auto-detection + manual column mapping |
| **Data Cleaning** | Missing value handling, duplicate removal, type correction, name standardization |
| **EDA** | 14+ interactive Plotly charts — histograms, box plots, line charts, bar charts, pie charts, heatmaps, scatter plots |
| **Yield Trends** | Year-wise crop yield trends, seasonal comparisons, growth rate analysis |
| **Regional Analysis** | High/Medium/Low productivity classification, crop-region heatmaps |
| **ML Prediction** | Linear Regression & Random Forest, model accuracy metrics, future yield prediction |
| **PDF Reports** | Professional multi-page PDF with branding, tables, insights |
| **Filters** | Crop, Region, Season, Year range — applied globally |
| **Downloads** | Cleaned CSV, Excel report, PDF summary |

---

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **Data Processing**: Pandas, NumPy
- **Visualization**: Plotly, Matplotlib, Seaborn
- **Machine Learning**: Scikit-learn (LinearRegression, RandomForestRegressor)
- **PDF Generation**: FPDF2
- **Excel Support**: OpenPyXL

---

## 📁 Project Structure

```
crop-yield-analysis/
├── app.py                  # Main Streamlit application
├── utils.py                # Data loading, column detection, helpers
├── data_cleaning.py        # Data quality & cleaning pipeline
├── visualization.py        # 14 interactive Plotly chart functions
├── ml_model.py             # ML training, evaluation & prediction
├── report_generator.py     # PDF report generation
├── requirements.txt        # Python dependencies
├── sample_dataset.csv      # 500-row sample Indian agriculture data
└── README.md               # This file
```

---

## 🚀 Setup & Run

### Prerequisites
- Python 3.9 or higher
- pip (Python package manager)

### Installation

1. **Clone or download** the project:
   ```bash
   cd crop-yield-analysis
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```bash
   streamlit run app.py
   ```

4. Open your browser at **http://localhost:8501**

---

## 📊 Sample Dataset

The included `sample_dataset.csv` contains **500+ rows** of realistic Indian agricultural data:

| Column | Description | Example |
|--------|-------------|---------|
| Crop | Crop name | Rice, Wheat, Maize |
| State | Indian state | Punjab, Maharashtra |
| District | District name | Amritsar, Pune |
| Season | Growing season | Kharif, Rabi, Zaid |
| Year | Calendar year | 2010–2024 |
| Area_Hectares | Cultivated area (ha) | 4500 |
| Production_Tonnes | Total production (tonnes) | 18000 |
| Yield_per_Hectare | Yield (tonnes/ha) | 4.0 |
| Rainfall_mm | Annual rainfall (mm) | 780 |
| Temperature_C | Avg temperature (°C) | 31.2 |

**Crops**: Rice, Wheat, Maize, Sugarcane, Cotton, Soybean, Groundnut, Potato, Mustard, Jowar  
**States**: Punjab, Haryana, UP, MP, Maharashtra, Karnataka, Tamil Nadu, West Bengal, Gujarat, Rajasthan

---

## 📖 How to Use

1. **Upload**: Navigate to "Upload & Configure" and upload your CSV/Excel file
2. **Map Columns**: Review auto-detected columns and adjust if needed
3. **Clean Data**: Go to "Data Cleaning" to inspect and fix data quality issues
4. **Explore**: Visit "Exploratory Analysis" for interactive charts
5. **Trends**: Check "Yield Trends" for crop performance over time
6. **Regions**: See "Regional Analysis" for productivity classification
7. **Predict**: Use "ML Predictions" to train models and forecast yields
8. **Download**: Get cleaned data, Excel reports, and PDF summaries

---

## 🎓 Suitable For

- 📚 College mini-project / final-year project presentations
- 💼 Resume portfolio & internship showcase
- 📈 Data analytics demonstrations
- 🌿 Agricultural research analytics
- 🏢 Professional agri-tech dashboards

---

## 📜 License

This project is open source under the [MIT License](https://opensource.org/licenses/MIT).

---

Built with ❤️ using Python & Streamlit
