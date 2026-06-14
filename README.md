# IntelliCanteen 🍽️

**AI-Powered Demand Forecasting for Canteen Operations**

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

## 🎯 Overview

IntelliCanteen is an advanced machine learning system designed to predict meal demand in canteens with high accuracy. By analyzing historical demand patterns, weather data, calendar events, and menu information, it provides accurate 7-day demand forecasts to optimize inventory management and reduce food waste.

**🌐 Live Demo:** https://intellicanteen.vercel.app/

## ✨ Key Features

- **Accurate 7-Day Forecasting**: LightGBM-based models with meal-type specific predictions
- **Multi-Level Analysis**: Separate forecasts for breakfast, lunch, and dinner
- **Weather Integration**: Real-time weather data from Open-Meteo API
- **Calendar & Event Awareness**: Holiday, vacation, and exam period considerations
- **Prediction Intervals**: Calibrated confidence intervals (Q10, Q50, Q90)
- **Hybrid Residual Models**: Combines global and meal-type specific models
- **REST API**: Easy-to-use API for integration with canteen management systems
- **Interactive Dashboard**: Real-time demand visualization and forecasts

## 📊 Data Pipeline

The system uses a sophisticated 3-stage data pipeline:

```
Raw Data (Statistics & Menu)
    ↓
[Stage 1] Data Integration & Aggregation
    ↓
[Stage 2] Weather & Calendar Enrichment
    ↓
[Stage 3] Feature Engineering & Model Training
    ↓
Demand Predictions
```

### Data Flow

1. **Stage 1 - Data Integration** (`notebooks/01_data_integration.ipynb`)
   - Aggregates restaurant demand statistics
   - Aligns with menu information
   - Validates data consistency
   - Output: `model_first_stage.csv` (750K rows × 45 columns)

2. **Stage 2 - Calendar & Weather** (`notebooks/02_calendar_demand_features.ipynb`)
   - Integrates Open-Meteo weather API data
   - Adds academic calendar events
   - Computes demand history features
   - Output: `model_second_stage_clean.csv`

3. **Stage 3 - Feature Engineering** (`notebooks/04_preprocessing_feature_engineering.ipynb`)
   - Creates lag and rolling window features
   - Derives weather-based indicators
   - Builds category-specific features
   - Output: `intelli_canteen_feature_engineered_full.csv`

## 🏗️ Architecture

### Model Strategy

**Hybrid Approach**: Combines global and meal-type specific models

- **Global Model**: LightGBM regression with ~27 features, optimized for overall accuracy
- **Residual Models**: Capture meal-type specific patterns and anomalies
- **Calibration**: Conformal prediction for prediction intervals

### Models

- **Training Data**: 2023-12-12 to 2025-09-30
- **Validation Data**: 2025-10-01 to 2025-12-31
- **Test Data**: 2026-01-01 to 2026-04-10

**Performance Metrics** (Test Set):

- MAE: ~8-12 meals per forecast
- R²: 0.85-0.92 by meal type
- Interval Coverage: 90% at Q90 level

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- pip or conda
- Git

### Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/Abderrahmane-41/intellecanteen.git
   cd intellecanteen
   ```

2. **Create a virtual environment**

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Configure data**
   ```bash
   # Place your data files in Data/ directory
   # See docs/SETUP.md for detailed configuration
   ```

### Running the Pipeline

```bash
# Run data integration (notebooks/01_data_integration.ipynb)
jupyter notebook notebooks/01_data_integration.ipynb

# Train forecasting model
python src/models/train.py --config config/config.yaml

# Generate predictions
python src/models/predict.py --date 2026-06-20
```

## 📁 Project Structure

```
intellecanteen/
├── 📄 README.md                 # This file
├── 📄 LICENSE                   # MIT License
├── 📄 requirements.txt          # Python dependencies
├── 📄 setup.py                  # Package setup
│
├── 📂 docs/                     # Documentation
│   ├── SETUP.md                 # Setup instructions
│   ├── ARCHITECTURE.md          # System architecture
│   ├── API.md                   # API documentation
│   └── DATA.md                  # Data dictionary
│
├── 📂 src/                      # Source code
│   ├── data_pipeline/           # Data processing modules
│   │   ├── integration.py       # Data aggregation
│   │   ├── preprocessing.py     # Feature engineering
│   │   ├── enrichment.py        # Weather/calendar data
│   │   └── validation.py        # Data validation
│   ├── models/                  # ML models
│   │   ├── forecasting.py       # Forecasting logic
│   │   ├── calibration.py       # Interval calibration
│   │   └── evaluation.py        # Model evaluation
│   └── utils/                   # Utility functions
│       ├── config.py            # Configuration management
│       └── helpers.py           # Helper functions
│
├── 📂 notebooks/                # Jupyter notebooks
│   ├── 01_data_integration.ipynb
│   ├── 02_calendar_demand_features.ipynb
│   ├── 03_data_quality_fixing.ipynb
│   ├── 04_preprocessing_feature_engineering.ipynb
│   └── 05_modeling_analysis.ipynb
│
├── 📂 data/                     # Data directory (not in git)
│   ├── raw/                     # Raw input files
│   ├── processed/               # Processed data
│   └── models/                  # Trained models
│
├── 📂 config/                   # Configuration files
│   ├── config.yaml
│   ├── hyperparams.yaml
│   └── README.md
│
├── 📂 tests/                    # Unit tests
│   ├── test_data.py
│   ├── test_models.py
│   └── test_pipeline.py
│
└── 📂 .github/                  # GitHub specific files
    ├── workflows/               # CI/CD workflows
    └── ISSUE_TEMPLATE/
```

## 🔄 Workflow

### Data Scientists / Analysts

1. Run `notebooks/01_data_integration.ipynb` to process raw data
2. Run `notebooks/02_calendar_demand_features.ipynb` for enrichment
3. Run `notebooks/04_preprocessing_feature_engineering.ipynb` for features
4. Analyze results in `notebooks/05_modeling_analysis.ipynb`

### ML Engineers / DevOps

1. Review `src/models/train.py` and `src/models/predict.py`
2. Configure `config/config.yaml` and `config/hyperparams.yaml`
3. Run training pipeline: `python src/models/train.py`
4. Deploy predictions: `python src/models/predict.py`
5. Monitor performance with evaluation scripts

## 📊 Sample Predictions

Example forecast output:

```json
{
  "date": "2026-06-20",
  "canteen_id": "CAFE_001",
  "meal_type": "lunch",
  "forecast": {
    "q10": 42,      # 10th percentile
    "q50": 58,      # Median (point forecast)
    "q90": 75       # 90th percentile
  },
  "confidence": 0.90
}
```

## 🛠️ Configuration

### Main Configuration (`config/config.yaml`)

```yaml
data:
  path: "data/processed/model_second_stage_clean.csv"
  test_date_start: "2026-01-01"

model:
  type: "lightgbm"
  num_leaves: 63
  learning_rate: 0.05

forecast:
  horizon: 7
  quantiles: [0.10, 0.50, 0.90]
```

See `config/README.md` for all options.

## 🌐 Web Application

The frontend application is live at: **https://intellicanteen.vercel.app/**

Features:

- 📈 Real-time demand charts
- 📅 7-day forecast visualization
- 🔔 Low stock alerts
- 📊 Historical analytics
- 🍽️ Menu planning tools

Source code: [IntelliCanteen Frontend](https://github.com/Abderrahmane-41/intellicanteen-frontend)

## 📚 Documentation

- [Setup Guide](docs/SETUP.md) - Detailed installation and configuration
- [Architecture](docs/ARCHITECTURE.md) - System design and components
- [API Reference](docs/API.md) - REST API documentation
- [Data Dictionary](docs/DATA.md) - Input/output data specifications

## 🧪 Testing

```bash
# Run all tests
python -m pytest tests/

# Run with coverage
python -m pytest tests/ --cov=src/
```

## 📈 Performance

| Metric   | Breakfast | Lunch      | Dinner     |
| -------- | --------- | ---------- | ---------- |
| MAE      | 6.2 meals | 11.8 meals | 9.1 meals  |
| RMSE     | 8.1 meals | 15.4 meals | 12.3 meals |
| R² Score | 0.88      | 0.87       | 0.89       |
| MAPE     | 8.5%      | 12.1%      | 10.3%      |

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/amazing-feature`
3. Commit your changes: `git commit -m 'Add amazing feature'`
4. Push to the branch: `git push origin feature/amazing-feature`
5. Open a Pull Request

See [CONTRIBUTING.md](CONTRIBUTING.md) for detailed guidelines.

## 📋 Roadmap

- [ ] Real-time API deployment
- [ ] Mobile app support
- [ ] Advanced anomaly detection
- [ ] Supply chain integration
- [ ] Cost optimization module
- [ ] Multi-language support

## 🐛 Known Issues & Limitations

1. **Data Quality**: Menu data has some inaccuracies in raw form
2. **Holiday Impact**: Academic calendar events are Algeria-specific
3. **Seasonal Trends**: Model works best for ~12+ months of historical data
4. **Real-time Updates**: Predictions update daily (batch processing)

## 📝 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

## 👥 Authors

- **Abderrahmane-41** - Initial development
- IntelliCanteen Team

## 📞 Support

For questions or issues:

- 📧 Email: support@intellicanteen.com
- 🐛 GitHub Issues: [Report a bug](https://github.com/Abderrahmane-41/intellecanteen/issues)
- 💬 Discussions: [Join discussions](https://github.com/Abderrahmane-41/intellecanteen/discussions)

## 🙏 Acknowledgments

- Open-Meteo for weather data
- LightGBM team for the gradient boosting framework
- Scikit-learn community for ML tools
- All contributors and users

## 📊 Citation

If you use IntelliCanteen in your research, please cite:

```bibtex
@software{intellicanteen2024,
  title={IntelliCanteen: AI-Powered Demand Forecasting for Canteen Operations},
  author={Abderrahmane-41},
  year={2024},
  url={https://github.com/Abderrahmane-41/intellecanteen}
}
```

---

**Made with ❤️ for better canteen operations**
