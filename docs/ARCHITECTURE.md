# System Architecture

Overview of IntelliCanteen's system design and components.

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                    Data Sources                                  │
│  ┌──────────────────┐  ┌──────────────────┐  ┌─────────────────┐│
│  │  Raw Statistics  │  │   Menu Data      │  │  Weather API    ││
│  │    (.xlsx)       │  │    (.xlsx)       │  │  (Open-Meteo)   ││
│  └──────────────────┘  └──────────────────┘  └─────────────────┘│
└───────────────────┬──────────────────────────────────────────────┘
                    │
                    ▼
        ┌───────────────────────┐
        │   Data Integration    │
        │   (Stage 1)           │
        │   - Aggregation       │
        │   - Validation        │
        │   - Joining           │
        └───────────────────────┘
                    │
                    ▼
        ┌───────────────────────┐
        │   Enrichment          │
        │   (Stage 2)           │
        │   - Weather           │
        │   - Calendar          │
        │   - Lags/History      │
        └───────────────────────┘
                    │
                    ▼
        ┌───────────────────────┐
        │ Feature Engineering   │
        │   (Stage 3)           │
        │   - Feature Creation  │
        │   - Normalization     │
        │   - Selection         │
        └───────────────────────┘
                    │
                    ▼
        ┌───────────────────────┐
        │  Model Training       │
        │   - Global Model      │
        │   - Residual Models   │
        │   - Calibration       │
        └───────────────────────┘
                    │
                    ▼
        ┌───────────────────────┐
        │  Predictions          │
        │   - Point Forecasts   │
        │   - Intervals (Q10-50-90)   │
        │   - Confidence Scores │
        └───────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────────────────────┐
│              Output Consumers                                    │
│  ┌──────────────────┐  ┌──────────────────┐  ┌─────────────────┐│
│  │  REST API        │  │  Web Dashboard   │  │  CSV/JSON       ││
│  │  (FastAPI)       │  │  (React)         │  │  Export         ││
│  └──────────────────┘  └──────────────────┘  └─────────────────┘│
└─────────────────────────────────────────────────────────────────┘
```

## Components

### 1. Data Pipeline

#### 1.1 Data Integration (Stage 1)

- **Input**: Raw Excel files (statistics + menu)
- **Process**:
  - Load and validate source data
  - Aggregate by canteen/date/meal_type
  - Align menu data with statistics
  - Create unified dataset
- **Output**: `model_first_stage.csv` (750K rows × 45 cols)

#### 1.2 Enrichment (Stage 2)

- **Input**: Stage 1 output + external data
- **Process**:
  - Fetch weather data from Open-Meteo
  - Add calendar/holiday information
  - Compute demand history features
  - Create lag variables (1d, 7d, 14d, 28d, 30d)
- **Output**: `model_second_stage_clean.csv`

#### 1.3 Feature Engineering (Stage 3)

- **Input**: Stage 2 output
- **Process**:
  - Create rolling window statistics
  - Derive interaction features
  - Normalize numerical features
  - Select final feature set
- **Output**: `intelli_canteen_feature_engineered_full.csv`

### 2. ML Models

#### Model Types

```
┌──────────────────────────────────────────────────┐
│  Hybrid Forecasting Ensemble                      │
├──────────────────────────────────────────────────┤
│  ┌──────────────────┐      ┌──────────────────┐  │
│  │  Global Model    │      │  Residual Models │  │
│  │  (All meals)     │      │  (By meal type)  │  │
│  │  LightGBM        │      │  3× LightGBM     │  │
│  │  ~27 features    │      │  Meal-specific   │  │
│  └──────────────────┘      └──────────────────┘  │
│           │                        │              │
│           └────────────┬───────────┘              │
│                        ▼                         │
│              Hybrid Predictions                 │
│              (Weighted Ensemble)                │
└──────────────────────────────────────────────────┘
```

#### 2.1 Global Model

- **Type**: LightGBM Regression
- **Input Features**: 27 common features
- **Hyperparameters**:
  - `num_leaves`: 63
  - `learning_rate`: 0.05
  - `min_child_samples`: 80
  - `feature_fraction`: 0.8
  - `bagging_fraction`: 0.8
  - `n_estimators`: 2000

- **Training Data**: All meal types combined
- **Output**: Point predictions + residuals

#### 2.2 Residual Models (Meal-Type Specific)

Three separate models for:

1. **Breakfast** (Sparse meal, early hours)
   - Uses breakfast-specific features
   - Hyperparameters optimized for low variance
2. **Lunch** (Peak demand, high variance)
   - Captures lunch-specific patterns
   - Extra regularization
3. **Dinner** (Medium demand)
   - Balanced hyperparameters
   - Weather-sensitive

#### 2.3 Prediction Intervals

**Method**: Conformal Prediction

```python
# For each forecast
point_forecast = global_model(features)
residual_forecast = residual_model(features)
hybrid_forecast = 0.7 * point_forecast + 0.3 * residual_forecast

# Calibrate intervals
q10_offset, q90_offset = calibration_params[meal_type]
q10 = hybrid_forecast + q10_offset
q50 = hybrid_forecast  # Median
q90 = hybrid_forecast + q90_offset
```

### 3. Data Structures

#### Feature Groups

**A. Temporal Features** (5)

- `day_of_week`, `day_of_year`, `month`, `quarter`, `is_weekend`

**B. Historical Features** (13)

- Lags: `lag_1d`, `lag_7d`, `lag_14d`, `lag_28d`, `lag_30d`
- Rolling means: `rolling_mean_7d`, `rolling_mean_14d`, `rolling_mean_30d`
- Rolling stats: `rolling_std_7d`, `rolling_std_30d`, `rolling_max_7d`, `rolling_min_7d`

**C. Weather Features** (15)

- Temperature: `temperature_2m_max`, `mean`, `min`, `apparent_temperature_max`
- Precipitation: `precipitation_sum`, rolling 3d/7d
- Conditions: `is_clear`, `is_cloudy`, `is_rainy`, `is_snowing`, `is_thunderstorm`
- Other: `humidity_2m`, `weather_severity`

**D. Calendar Features** (11)

- Holidays: `is_holiday`, `is_religion_holiday`, `is_national_holiday`, `is_international_holiday`
- Academic: `is_exam_period`, `is_midterm_period`, `is_final_period`, `is_semester_start`
- Vacation: `is_day_off`, `is_vacation`, `is_ramadan`

**E. Menu Features** (8)

- Item counts: `n_bread_items`, `n_protein_items`, `n_main_dish_items`
- More: `n_side_dish_items`, `n_soup_items`, `n_dessert_items`, `n_drink_items`, `n_spread_items`
- Meta: `has_menu`, `n_raw_menu_items`

### 4. API Layer

#### REST Endpoints

```
POST /forecast
  Request:  {"canteen_id": "...", "date": "YYYY-MM-DD"}
  Response: {"forecast": [{date, meal_type, q10, q50, q90}, ...]}

GET /status
  Response: {"status": "healthy", "last_update": "..."}

GET /health
  Response: {"status": "ok", "models_loaded": true}
```

### 5. Configuration Management

```
config/
├── config.yaml          # Main configuration
├── hyperparams.yaml     # Model hyperparameters
└── credentials.yaml     # API credentials (gitignored)
```

## Data Flow

### Training Pipeline

```
Raw Data Files
    ↓
[Load & Validate]
    ↓
[Aggregate & Join]  → model_first_stage.csv
    ↓
[Enrich with Weather/Calendar]
    ↓
[Feature Engineering] → intelli_canteen_feature_engineered_full.csv
    ↓
[Train/Val/Test Split]
    ↓
[Train Global Model]  ─┐
[Train Residual Models] ├→ [Calibrate Intervals]
[Train Baseline Models] ─┘
    ↓
[Model Artifacts]
├── breakfast_model.pkl
├── lunch_model.pkl
├── dinner_model.pkl
└── calibration_params.json
```

### Inference Pipeline

```
Input Request
    ↓
[Load Latest Data]
    ↓
[Feature Engineering]
    ↓
[Load Models]
    ↓
[Generate Predictions]
├── Global Model
├── Residual Models
└── Calibrate Intervals
    ↓
[Format Response]
    ↓
[Return Predictions]
```

## Technology Stack

| Component               | Technology   | Version        |
| ----------------------- | ------------ | -------------- |
| **Language**            | Python       | 3.8+           |
| **ML Framework**        | LightGBM     | 4.0+           |
| **Data Processing**     | Pandas       | 1.5+           |
| **Numerical Computing** | NumPy        | 1.21+          |
| **Scikit-learn**        | Scikit-learn | 1.0+           |
| **API Framework**       | FastAPI      | 0.100+         |
| **Web Server**          | Uvicorn      | 0.24+          |
| **Frontend**            | React        | 18+            |
| **Database**            | PostgreSQL   | 14+ (optional) |
| **Containerization**    | Docker       | 20+            |

## Performance Characteristics

### Training

- **Time**: ~2-5 minutes for full pipeline
- **Memory**: ~4GB RAM recommended
- **Disk**: ~500MB for models and features

### Inference

- **Latency**: <100ms per prediction
- **Throughput**: 1000+ predictions/second
- **Memory**: ~500MB for loaded models

## Scalability Considerations

### Horizontal Scaling

- Multiple API servers behind load balancer
- Distributed model serving (Ray, TensorFlow Serving)
- Cache predictions with TTL

### Vertical Scaling

- Optimize feature engineering
- Model quantization
- Parallel processing with multiprocessing

### Data Growth

- Partition data by date range
- Archive old historical data
- Implement incremental learning

## Monitoring & Logging

### Key Metrics

- Model prediction latency
- Feature computation time
- API response times
- Data quality metrics

### Logging

```
logs/
├── app.log          # Application logs
├── model.log        # Model training logs
├── inference.log    # Prediction logs
└── errors.log       # Error logs
```

## Security Considerations

1. **Data Privacy**: Anonymization of personal info
2. **API Security**: JWT authentication, rate limiting
3. **Model Security**: Signed model artifacts
4. **Infrastructure**: HTTPS, VPN, firewall rules

## Deployment Architecture

```
┌─────────────────────────────────────────┐
│       Deployment Environments           │
├─────────────────────────────────────────┤
│                                         │
│  ┌─ Development                        │
│  │  (Local machine)                    │
│  │                                     │
│  ┌─ Staging                           │
│  │  (Pre-production testing)           │
│  │                                     │
│  ┌─ Production                        │
│     (Vercel + Backend API)             │
│                                         │
└─────────────────────────────────────────┘
```

## Future Enhancements

1. **Real-time Learning**: Incremental model updates
2. **Ensemble Methods**: Stacking, blending
3. **Time Series Models**: ARIMA, Prophet comparison
4. **Deep Learning**: LSTM, Transformer-based models
5. **Causal Inference**: Intervention analysis

---

See [API.md](API.md) for detailed API specifications.
