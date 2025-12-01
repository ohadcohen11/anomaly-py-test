# Code Structure - Modular Anomaly Detection

## ✅ New File Organization

```
anomaly_detection_v2/
├── config.py          # ← Configuration (VERTICALS)
├── database.py        # ← SQL queries & Trino connection
├── processing.py      # ← Metrics calculation & aggregations
├── detection.py       # ← Anomaly detection logic
├── app.py             # ← Streamlit UI (needs cleanup)
└── README.md          # ← Documentation
```

## 📄 File Descriptions

### `config.py` ✅ DONE
**What it contains:**
- `VERTICALS` dictionary with all vertical configurations
- Includes Dating (all 6 advertisers), VOIP, POS, MS, CRM, Website Builders, Mattresses, Payroll

**Example usage:**
```python
from config import VERTICALS
print(VERTICALS['DATING']['advertiser_ids'])  # [76, 82, 100048, ...]
```

---

### `database.py` ✅ DONE
**What it contains:**
- `get_trino_connection()` - Creates cached connection
- `execute_query(query)` - Runs SQL and returns DataFrame
- `build_daily_stats_query(advertiser_ids, start_date, end_date)` - Builds the main query

**Example usage:**
```python
from database import execute_query, build_daily_stats_query

query = build_daily_stats_query([76, 82], '2025-11-01', '2025-11-14')
data = execute_query(query)
```

---

### `processing.py` ✅ DONE
**What it contains:**
- `calculate_metrics(df)` - Calculates ROI, CPC, CPAL, SCTR, COTAL, etc.
- `aggregate_daily(df)` - Rolls up by date
- `aggregate_by_dimension(df, dimension)` - Rolls up by account/device/campaign
- `format_metric_value(metric, value)` - Formats $2.50, 150.5%, etc.

**Example usage:**
```python
from processing import calculate_metrics, aggregate_daily

daily = aggregate_daily(raw_data)  # Get daily totals
print(daily[['cost', 'revenue', 'ROI']])
```

---

### `detection.py` ✅ DONE
**What it contains:**
- `Anomaly` class - Data structure for anomalies
- `detect_anomalies(daily_df, target_date, threshold)` - Finds significant changes
- `find_root_causes(raw_df, metric, target_date)` - Identifies drivers (account/device/campaign)

**Example usage:**
```python
from detection import detect_anomalies, find_root_causes

anomalies = detect_anomalies(daily_df, '2025-11-17', threshold=5.0)
for anomaly in anomalies:
    print(f"{anomaly.metric_name}: {anomaly.change_pct:+.1f}%")
    anomaly.root_causes = find_root_causes(raw_df, anomaly.metric_name, '2025-11-17')
```

---

### `app.py` ⚠️ NEEDS CLEANUP
**Current state:**
- Still contains ALL the code (duplicated from other files)
- Needs to be cleaned up to only import from modules

**What it SHOULD contain:**
- Just the Streamlit UI code
- Imports from the 4 modules above
- No business logic, just UI components

---

## 🔧 Next Steps

### Option 1: Clean up app.py (Recommended)
Remove duplicated code from app.py and keep only:
- Imports from modules
- Streamlit UI components (sidebar, tabs, buttons)
- No SQL, no calculations, no detection logic

### Option 2: Keep as is
- Leave app.py with all code (works but messy)
- Use the separate modules for future development

### Option 3: Start fresh
- Create new `app_clean.py` that only imports from modules
- Keep old `app.py` as backup

## 📊 How to Use

**Current way (still works):**
```bash
streamlit run app.py
```

**Future way (after cleanup):**
```python
# In app.py:
from config import VERTICALS
from database import execute_query, build_daily_stats_query
from processing import aggregate_daily
from detection import detect_anomalies

# Then just UI code...
```

---

## ✅ What's Working Now

1. ✅ **Dating vertical** includes all 6 advertisers
2. ✅ **Advertiser selection** UI with checkboxes
3. ✅ **Modular code** split into 4 files
4. ✅ **Config import** ready to use

## 🚧 What Needs Work

1. ⚠️ app.py still has duplicate code
2. ⚠️ Decision tree wizard code (you don't need this)

**Would you like me to clean up app.py now?**
