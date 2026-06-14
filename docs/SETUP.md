# Setup Guide

Complete setup instructions for IntelliCanteen.

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Installation](#installation)
3. [Configuration](#configuration)
4. [Data Setup](#data-setup)
5. [Running the Pipeline](#running-the-pipeline)
6. [Docker Setup](#docker-setup)
7. [Troubleshooting](#troubleshooting)

## Prerequisites

- **Python**: 3.8 or higher
- **Git**: For cloning the repository
- **Virtual Environment**: venv or conda
- **RAM**: Minimum 4GB (8GB recommended)
- **Disk Space**: ~2GB for data and models

### Optional

- **Docker**: For containerized deployment
- **Jupyter**: For notebook execution
- **PostgreSQL**: For data storage (optional)

## Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/Abderrahmane-41/intellecanteen.git
cd intellecanteen
```

### Step 2: Create Virtual Environment

**Using venv:**

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

**Using conda:**

```bash
conda create -n intellicanteen python=3.9
conda activate intellicanteen
```

### Step 3: Install Dependencies

```bash
# Upgrade pip
pip install --upgrade pip

# Install requirements
pip install -r requirements.txt
```

This will install:

- pandas, numpy, scikit-learn (data science)
- lightgbm (machine learning)
- jupyter (notebooks)
- requests, aiohttp (APIs)
- pytest (testing)
- pyyaml (configuration)
- And more...

### Step 4: Verify Installation

```bash
python -c "import pandas; import lightgbm; print('Installation successful!')"
```

## Configuration

### 1. Create `.env` File

Create `.env` in the project root:

```bash
# API Keys
OPENMETEO_API_KEY=your_key_here  # Free API, no key needed
OPENMETEO_URL=https://archive-api.open-meteo.com/v1/archive

# Data Paths
RAW_DATA_DIR=data/raw
PROCESSED_DATA_DIR=data/processed
MODELS_DIR=data/models

# Model Parameters
FORECAST_HORIZON=7
QUANTILES=0.1,0.5,0.9

# Logging
LOG_LEVEL=INFO
LOG_FILE=logs/intellicanteen.log
```

### 2. Configure `config/config.yaml`

Edit the main configuration file:

```yaml
# Data Configuration
data:
  raw_dir: "data/raw"
  processed_dir: "data/processed"
  models_dir: "data/models"

  # File paths
  stats_file: "Statistics_per_day_type_client_20260410_anonymized.xlsx"
  menu_file: "Menu_20260411_anonymized.xlsx"

  # Date ranges (format: YYYY-MM-DD)
  train_start: "2023-12-12"
  val_start: "2025-10-01"
  test_start: "2026-01-01"

# Model Configuration
model:
  type: "lightgbm"
  hyperparameters:
    num_leaves: 63
    learning_rate: 0.05
    min_child_samples: 80
    feature_fraction: 0.8
    bagging_fraction: 0.8

# Forecast Configuration
forecast:
  horizon: 7
  quantiles:
    - 0.10
    - 0.50
    - 0.90

  # Calibration (conformal prediction)
  calibration:
    method: "quantile"
    target_coverage: 0.90

# API Configuration
api:
  weather:
    provider: "openmeteo"
    url: "https://archive-api.open-meteo.com/v1/archive"
    timeout: 30

# Logging
logging:
  level: "INFO"
  file: "logs/intellicanteen.log"
  console: true
```

### 3. Configure Hyperparameters

Edit `config/hyperparams.yaml`:

```yaml
breakfast:
  num_leaves: 31
  learning_rate: 0.05
  min_child_samples: 100

lunch:
  num_leaves: 63
  learning_rate: 0.05
  min_child_samples: 80

dinner:
  num_leaves: 47
  learning_rate: 0.05
  min_child_samples: 90

global:
  num_leaves: 63
  learning_rate: 0.05
  min_child_samples: 80
```

## Data Setup

### Directory Structure

```
data/
├── raw/                          # Raw input files (not in git)
│   ├── Statistics_per_day_type_client_20260410_anonymized.xlsx
│   ├── Menu_20260411_anonymized.xlsx
│   └── special_days.csv          # Optional: custom holidays
│
├── processed/                     # Processed data
│   ├── model_first_stage.csv      # After data integration
│   ├── model_second_stage_clean.csv  # After weather enrichment
│   └── intelli_canteen_feature_engineered_full.csv  # Final features
│
└── models/                        # Trained models
    ├── breakfast_model.pkl
    ├── lunch_model.pkl
    ├── dinner_model.pkl
    └── global_model.pkl
```

### Preparing Data

1. **Place raw files in `data/raw/`:**
   - Copy your statistics Excel file
   - Copy your menu Excel file
   - Optionally add `special_days.csv` with custom holidays

2. **File Format Requirements:**

   **Statistics File:**
   - Columns: date, resto_id, breakfast, lunch, dinner, etc.
   - Format: .xlsx
   - Date format: YYYY-MM-DD

   **Menu File:**
   - Columns: dou_code, date, meal_type_id, meal_items, etc.
   - Format: .xlsx
   - Meal types: 1 (breakfast), 2 (lunch), 3 (dinner)

   **Special Days File (optional):**

   ```csv
   date,is_holiday,holiday_name
   2024-01-01,1,New Year
   2024-04-10,1,Algerian Independence Day
   ```

## Running the Pipeline

### Option 1: Using Jupyter Notebooks

```bash
jupyter notebook notebooks/01_data_integration.ipynb
```

Run notebooks in order:

1. `01_data_integration.ipynb` - Data aggregation
2. `02_calendar_demand_features.ipynb` - Calendar & weather
3. `03_data_quality_fixing.ipynb` - Clean data
4. `04_preprocessing_feature_engineering.ipynb` - Feature engineering
5. `05_modeling_analysis.ipynb` - Model training & analysis

### Option 2: Using Python Scripts

```bash
# Full pipeline
python src/models/train.py \
  --config config/config.yaml \
  --data data/processed/intelli_canteen_feature_engineered_full.csv

# Predictions only
python src/models/predict.py \
  --date 2026-06-20 \
  --output predictions.json
```

### Option 3: Using Make (if Makefile exists)

```bash
make clean           # Clean processed data and models
make data            # Run data pipeline
make train           # Train models
make predict         # Generate predictions
make evaluate        # Evaluate model performance
make all             # Run complete pipeline
```

## Docker Setup

### Build Docker Image

```bash
docker build -t intellicanteen:latest .
```

### Run Container

```bash
docker run -it \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/config:/app/config \
  intellicanteen:latest \
  python src/models/train.py --config config/config.yaml
```

### Docker Compose (for full stack)

```bash
docker-compose up -d
```

## API Usage

### Starting the API Server

```bash
python src/api/server.py --host 0.0.0.0 --port 5000
```

### Example API Call

```bash
curl -X POST http://localhost:5000/forecast \
  -H "Content-Type: application/json" \
  -d '{
    "canteen_id": "CAFE_001",
    "date": "2026-06-20",
    "horizon": 7
  }'
```

Response:

```json
{
  "status": "success",
  "forecast": [
    {
      "date": "2026-06-20",
      "meal_type": "breakfast",
      "q10": 42,
      "q50": 58,
      "q90": 75
    },
    ...
  ]
}
```

## Troubleshooting

### Common Issues

**1. Import Error: No module named 'lightgbm'**

```bash
pip install lightgbm
# If that fails, try:
pip install lightgbm --no-cache-dir
```

**2. Data File Not Found**

- Check that files are in `data/raw/` directory
- Verify file names match configuration
- Check permissions on data directory

**3. Memory Error During Training**

```bash
# Reduce batch size in config.yaml
# Or increase system memory
# Or use data sampling
```

**4. API Port Already in Use**

```bash
# Use different port
python src/api/server.py --port 5001
```

**5. CUDA/GPU Issues**

```bash
# Force CPU usage
export CUDA_VISIBLE_DEVICES=-1
python src/models/train.py ...
```

### Checking Logs

```bash
tail -f logs/intellicanteen.log
```

### Reset Environment

```bash
# Remove virtual environment
rm -rf venv/

# Remove cache files
find . -type d -name __pycache__ -exec rm -r {} +
find . -type f -name "*.pyc" -delete

# Reinstall
python -m venv venv
pip install -r requirements.txt
```

## Next Steps

1. ✅ Installation complete
2. 📊 Prepare your data (see Data Setup)
3. 🚀 Run the pipeline (see Running the Pipeline)
4. 📈 Check predictions in output folder
5. 🌐 Deploy to production (see docs/DEPLOYMENT.md)

## Getting Help

- Check [docs/](docs/) directory for detailed documentation
- Review [notebooks/](notebooks/) for example usage
- Open an issue on GitHub: https://github.com/Abderrahmane-41/intellecanteen/issues

---

**Last Updated:** 2024
