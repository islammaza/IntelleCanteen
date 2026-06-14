# REST API Documentation

Complete API reference for IntelliCanteen forecasting service.

## Base URL

```
http://localhost:5000/api/v1
# or
https://api.intellicanteen.com/api/v1
```

## Authentication

All requests require an API key in the header:

```
Authorization: Bearer YOUR_API_KEY
```

## Endpoints

### 1. Generate Forecast

**POST** `/forecast`

Generate demand forecasts for one or more canteens.

#### Request

```json
{
  "canteen_id": "CAFE_001",
  "date": "2026-06-20",
  "horizon": 7,
  "meal_types": ["breakfast", "lunch", "dinner"]
}
```

#### Parameters

| Parameter  | Type                | Required | Description                                     |
| ---------- | ------------------- | -------- | ----------------------------------------------- |
| canteen_id | string              | Yes      | Unique canteen identifier                       |
| date       | string (YYYY-MM-DD) | Yes      | Forecast start date                             |
| horizon    | integer             | No       | Days to forecast (default: 7, max: 30)          |
| meal_types | array[string]       | No       | Filter by meal types (breakfast, lunch, dinner) |

#### Response (200 OK)

```json
{
  "status": "success",
  "canteen_id": "CAFE_001",
  "generated_at": "2026-06-14T10:30:45Z",
  "forecast": [
    {
      "date": "2026-06-20",
      "meal_type": "breakfast",
      "q10": 42,
      "q50": 58,
      "q90": 75,
      "confidence": 0.9
    },
    {
      "date": "2026-06-20",
      "meal_type": "lunch",
      "q10": 85,
      "q50": 112,
      "q90": 138,
      "confidence": 0.9
    },
    {
      "date": "2026-06-20",
      "meal_type": "dinner",
      "q10": 65,
      "q50": 88,
      "q90": 110,
      "confidence": 0.9
    }
  ]
}
```

#### Response Fields

| Field        | Type              | Description                     |
| ------------ | ----------------- | ------------------------------- |
| status       | string            | Response status (success/error) |
| canteen_id   | string            | Requested canteen ID            |
| generated_at | string (ISO 8601) | When forecast was generated     |
| forecast     | array             | Array of forecast objects       |
| q10          | integer           | 10th percentile (optimistic)    |
| q50          | integer           | 50th percentile (median)        |
| q90          | integer           | 90th percentile (pessimistic)   |
| confidence   | number            | Confidence level of intervals   |

#### Error Responses

```json
// 400 Bad Request
{
  "status": "error",
  "error_code": "INVALID_DATE",
  "message": "Invalid date format. Use YYYY-MM-DD"
}

// 404 Not Found
{
  "status": "error",
  "error_code": "CANTEEN_NOT_FOUND",
  "message": "Canteen CAFE_999 not found"
}

// 429 Too Many Requests
{
  "status": "error",
  "error_code": "RATE_LIMITED",
  "message": "Rate limit exceeded. Retry after 60 seconds",
  "retry_after": 60
}

// 500 Internal Server Error
{
  "status": "error",
  "error_code": "SERVER_ERROR",
  "message": "Internal server error. Please try again later"
}
```

### 2. Batch Forecast

**POST** `/forecast/batch`

Generate forecasts for multiple canteens in one request.

#### Request

```json
{
  "canteens": [
    {
      "canteen_id": "CAFE_001",
      "date": "2026-06-20"
    },
    {
      "canteen_id": "CAFE_002",
      "date": "2026-06-20"
    }
  ],
  "horizon": 7
}
```

#### Response (200 OK)

```json
{
  "status": "success",
  "count": 2,
  "results": [
    {
      "canteen_id": "CAFE_001",
      "forecast": [...]
    },
    {
      "canteen_id": "CAFE_002",
      "forecast": [...]
    }
  ]
}
```

### 3. Historical Data

**GET** `/history/{canteen_id}`

Get historical demand data for a canteen.

#### Parameters

| Parameter  | Type   | Required | Description                     |
| ---------- | ------ | -------- | ------------------------------- |
| canteen_id | string | Yes      | Canteen identifier (path param) |
| start_date | string | No       | Start date (YYYY-MM-DD)         |
| end_date   | string | No       | End date (YYYY-MM-DD)           |
| meal_type  | string | No       | Filter by meal type             |

#### Response (200 OK)

```json
{
  "status": "success",
  "canteen_id": "CAFE_001",
  "data": [
    {
      "date": "2024-01-01",
      "meal_type": "breakfast",
      "demand": 45
    },
    {
      "date": "2024-01-01",
      "meal_type": "lunch",
      "demand": 120
    },
    {
      "date": "2024-01-01",
      "meal_type": "dinner",
      "demand": 95
    }
  ]
}
```

### 4. Model Status

**GET** `/models/status`

Get information about loaded models.

#### Response (200 OK)

```json
{
  "status": "healthy",
  "models": {
    "breakfast": {
      "loaded": true,
      "last_updated": "2026-06-14T08:00:00Z",
      "feature_count": 27,
      "model_version": "1.0.0"
    },
    "lunch": {
      "loaded": true,
      "last_updated": "2026-06-14T08:00:00Z",
      "feature_count": 27,
      "model_version": "1.0.0"
    },
    "dinner": {
      "loaded": true,
      "last_updated": "2026-06-14T08:00:00Z",
      "feature_count": 27,
      "model_version": "1.0.0"
    },
    "global": {
      "loaded": true,
      "last_updated": "2026-06-14T08:00:00Z",
      "feature_count": 27,
      "model_version": "1.0.0"
    }
  },
  "api_version": "1.0.0",
  "uptime_seconds": 3600
}
```

### 5. Health Check

**GET** `/health`

Check if API is operational.

#### Response (200 OK)

```json
{
  "status": "healthy",
  "timestamp": "2026-06-14T10:30:45Z",
  "database": "connected",
  "models": "ready",
  "api_version": "1.0.0"
}
```

### 6. Metrics & Analytics

**GET** `/metrics/performance`

Get model performance metrics.

#### Response (200 OK)

```json
{
  "status": "success",
  "metrics": {
    "breakfast": {
      "mae": 6.2,
      "rmse": 8.1,
      "r2_score": 0.88,
      "mape": 8.5
    },
    "lunch": {
      "mae": 11.8,
      "rmse": 15.4,
      "r2_score": 0.87,
      "mape": 12.1
    },
    "dinner": {
      "mae": 9.1,
      "rmse": 12.3,
      "r2_score": 0.89,
      "mape": 10.3
    }
  }
}
```

## Examples

### Python

```python
import requests
import json

api_key = "your_api_key_here"
base_url = "http://localhost:5000/api/v1"

headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json"
}

# Single forecast
response = requests.post(
    f"{base_url}/forecast",
    headers=headers,
    json={
        "canteen_id": "CAFE_001",
        "date": "2026-06-20",
        "horizon": 7
    }
)

forecast = response.json()
print(forecast)

# Batch forecast
response = requests.post(
    f"{base_url}/forecast/batch",
    headers=headers,
    json={
        "canteens": [
            {"canteen_id": "CAFE_001", "date": "2026-06-20"},
            {"canteen_id": "CAFE_002", "date": "2026-06-20"}
        ]
    }
)
```

### cURL

```bash
# Single forecast
curl -X POST http://localhost:5000/api/v1/forecast \
  -H "Authorization: Bearer your_api_key" \
  -H "Content-Type: application/json" \
  -d '{
    "canteen_id": "CAFE_001",
    "date": "2026-06-20",
    "horizon": 7
  }'

# Historical data
curl -X GET "http://localhost:5000/api/v1/history/CAFE_001?start_date=2024-01-01&end_date=2024-12-31" \
  -H "Authorization: Bearer your_api_key"

# Health check
curl -X GET http://localhost:5000/api/v1/health
```

### JavaScript

```javascript
const apiKey = "your_api_key";
const baseUrl = "http://localhost:5000/api/v1";

async function getForecast(canteenId, date) {
  const response = await fetch(`${baseUrl}/forecast`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${apiKey}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      canteen_id: canteenId,
      date: date,
      horizon: 7,
    }),
  });

  return await response.json();
}

// Usage
getForecast("CAFE_001", "2026-06-20").then((data) => console.log(data));
```

## Error Codes

| Code              | Status | Description                |
| ----------------- | ------ | -------------------------- |
| INVALID_DATE      | 400    | Invalid date format        |
| INVALID_CANTEEN   | 400    | Invalid canteen ID         |
| MISSING_PARAMETER | 400    | Required parameter missing |
| CANTEEN_NOT_FOUND | 404    | Canteen doesn't exist      |
| UNAUTHORIZED      | 401    | Invalid API key            |
| RATE_LIMITED      | 429    | Too many requests          |
| SERVER_ERROR      | 500    | Internal server error      |
| MODEL_ERROR       | 503    | Models unavailable         |
| DATABASE_ERROR    | 503    | Database connection error  |

## Rate Limiting

```
- Free tier: 100 requests/hour
- Pro tier: 10,000 requests/hour
- Enterprise: Unlimited
```

Rate limit info in response headers:

```
X-RateLimit-Limit: 100
X-RateLimit-Remaining: 99
X-RateLimit-Reset: 1623456789
```

## Response Formats

All responses are JSON with standard format:

```json
{
  "status": "success|error",
  "data": {...},
  "error_code": "CODE",
  "message": "Human readable message",
  "timestamp": "2026-06-14T10:30:45Z"
}
```

## Versioning

Current API version: **1.0.0**

Breaking changes will increment major version (v2, v3, etc.)

---

For more information, visit: https://api.intellicanteen.com/docs
