# Anomaly Detection App - Code Structure Guide

## Current File: `app.py` (1500+ lines)

The code is organized in sections. Here's what each section does:

### 1. CONFIGURATION (Lines 1-75)
- **VERTICALS**: Defines all verticals (Dating, VOIP, POS, etc.)
- Each vertical has: name, advertiser_ids, primary_cpa_metric

### 2. DATABASE (Lines 76-247)
- **get_trino_connection()**: Connects to database
- **execute_query()**: Runs SQL queries
- **build_daily_stats_query()**: Builds the main SQL query

### 3. DATA PROCESSING (Lines 248-318)
- **calculate_metrics()**: Calculates ROI, CPC, CPAL, SCTR, etc.
- **aggregate_daily()**: Rolls up data by date
- **aggregate_by_dimension()**: Rolls up by account/device/campaign

### 4. ANOMALY DETECTION (Lines 319-479)
- **Anomaly class**: Data structure for anomalies
- **detect_anomalies()**: Finds metrics that changed significantly
- **find_root_causes()**: Identifies which accounts/devices/campaigns drove the change

### 5. DECISION TREE (Lines 480-572)
- **build_decision_tree_explanation()**: ML tree to explain anomalies
- Shows which metrics best distinguish anomaly date from baseline

### 6. INTERACTIVE DIAGNOSTIC (Lines 574-857)
⚠️ **THIS IS THE CONFUSING PART YOU DON'T NEED**
- DiagnosticNode, analyze_specific_source, etc.
- This was the "wizard" - we can remove this

### 7. REPORT GENERATION (Lines 858-1110)
- **format_metric_value()**: Formats $,  %, etc.
- **generate_tree_visualization_html()**: Shows tree with averages
- **generate_report_html()**: Creates the anomaly report

### 8. STREAMLIT UI (Lines 1111-end)
- **main()**: The app interface
- Tabs: Anomaly Report, Diagnostic Wizard, Decision Tree, Daily KPIs, Raw Data

---

## What You Actually Want

You want a **simple tree visualization** showing:
1. Decision: "Is ROI ≤ 145?"
2. If YES → show average values for that group
3. If NO → show average values for that group

**NOT** the complex interactive wizard I built.

---

## Next Steps - Choose One:

**Option A: Remove Complexity**
- Delete the diagnostic wizard code (lines 574-857)
- Keep only: Config, Database, Data Processing, Anomaly Detection, Simple Reports, UI
- Result: Cleaner app.py (~800 lines instead of 1500)

**Option B: Split into Modules**
```
config.py           - VERTICALS configuration
database.py         - Trino connection & queries
processing.py       - Calculate metrics & aggregations
detection.py        - Anomaly detection logic
visualization.py    - HTML reports & trees
app.py              - Streamlit UI only (~200 lines)
```

**Option C: Just Explain Current Code**
- I add detailed comments to current app.py
- You keep it as one file but understand each section

Which do you prefer?
