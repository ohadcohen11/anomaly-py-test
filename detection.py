"""
Anomaly Detection Logic
Detects anomalies and finds root causes
"""

import pandas as pd
from dataclasses import dataclass
from typing import List, Dict
from processing import aggregate_by_dimension


@dataclass
class Anomaly:
    """Data structure for detected anomalies"""
    metric_name: str
    current_value: float
    baseline_value: float
    change_pct: float
    absolute_change: float
    severity: str  # CRITICAL, WARNING, POSITIVE
    root_causes: List[Dict]


def detect_anomalies(daily_df: pd.DataFrame, target_date: str, threshold_pct: float = 5.0) -> List[Anomaly]:
    """
    Detect anomalies by comparing target date to baseline average

    Direction logic:
    - Cost metrics (CPC, CPAL, CPL, CPOC): INCREASE = BAD, DECREASE = GOOD
    - Performance metrics (SCTR, COTAL, ROI, EPL, EPAL): INCREASE = GOOD, DECREASE = BAD

    Args:
        daily_df: Daily aggregated data
        target_date: Date to analyze (YYYY-MM-DD)
        threshold_pct: Minimum % change to flag as anomaly

    Returns:
        List of Anomaly objects sorted by severity
    """
    metrics_to_check = ['CPC', 'CPAL', 'COTAL', 'SCTR', 'ROI', 'CPL', 'EPL', 'EPAL', 'ALTAS', 'OCTL']

    # Cost metrics: higher = worse
    cost_metrics = ['CPC', 'CPAL', 'CPL', 'CPOC']
    # Performance metrics: higher = better
    performance_metrics = ['SCTR', 'COTAL', 'ROI', 'EPL', 'EPAL', 'ALTAS', 'OCTL', 'EPAS', 'EPS']

    # Split target vs baseline
    target_data = daily_df[daily_df['stats_date_tz'].astype(str) == target_date]
    baseline_data = daily_df[daily_df['stats_date_tz'].astype(str) != target_date]

    if target_data.empty or baseline_data.empty:
        return []

    target_row = target_data.iloc[0]
    baseline_avg = baseline_data[metrics_to_check].mean()

    anomalies = []

    for metric in metrics_to_check:
        current_val = float(target_row[metric])
        baseline_val = float(baseline_avg[metric])

        if baseline_val == 0:
            continue

        change_pct = ((current_val - baseline_val) / baseline_val) * 100
        absolute_change = current_val - baseline_val

        # Check if significant
        if abs(change_pct) >= threshold_pct:
            # Determine if this is a NEGATIVE or POSITIVE change
            is_negative_change = False

            if metric in cost_metrics:
                # For cost metrics: increase is bad
                is_negative_change = (change_pct > 0)
            elif metric in performance_metrics:
                # For performance metrics: decrease is bad
                is_negative_change = (change_pct < 0)

            # Determine severity based on magnitude and direction
            if is_negative_change:
                # Bad change
                if abs(change_pct) >= 10:
                    severity = "CRITICAL"
                else:
                    severity = "WARNING"
            else:
                # Good change - mark as POSITIVE
                severity = "POSITIVE"

            anomalies.append(Anomaly(
                metric_name=metric,
                current_value=current_val,
                baseline_value=round(baseline_val, 2),
                change_pct=round(change_pct, 1),
                absolute_change=round(absolute_change, 2),
                severity=severity,
                root_causes=[]
            ))

    # Sort by severity (show problems first), then by magnitude
    severity_order = {"CRITICAL": 0, "WARNING": 1, "POSITIVE": 2}
    anomalies.sort(key=lambda x: (severity_order[x.severity], -abs(x.change_pct)))

    return anomalies[:5]


def find_root_causes(raw_df: pd.DataFrame, metric: str, target_date: str, threshold: float = 10.0) -> List[Dict]:
    """
    Find which dimensions (account, device, campaign, etc.) are driving the anomaly

    Improvements:
    - Cap extreme percentages at -100% to +200%
    - Require minimum cost share (5%) to be considered
    - Sort by impact (cost share × change magnitude)

    Args:
        raw_df: Raw data with all dimensions
        metric: Metric to analyze
        target_date: Date to analyze
        threshold: Minimum % change to flag

    Returns:
        List of root cause dictionaries with dimension, value, change_pct, cost_share
    """
    dimensions = ['account_name', 'page', 'device', 'campaign_quality', 'campaign_segment']
    root_causes = []

    # Calculate total cost for the target date for cost share calculation
    target_df = raw_df[raw_df['stats_date_tz'].astype(str) == target_date]
    total_target_cost = target_df['cost'].sum() if 'cost' in target_df.columns else 0

    for dim in dimensions:
        dim_df = aggregate_by_dimension(raw_df, dim)
        if dim_df.empty or metric not in dim_df.columns:
            continue

        # Get target and baseline for each dimension value
        target_data = dim_df[dim_df['stats_date_tz'].astype(str) == target_date]
        baseline_data = dim_df[dim_df['stats_date_tz'].astype(str) != target_date]

        for _, target_row in target_data.iterrows():
            dim_value = target_row[dim]
            if pd.isna(dim_value) or str(dim_value).strip() == '':
                continue

            baseline_rows = baseline_data[baseline_data[dim] == dim_value]
            if baseline_rows.empty:
                continue

            baseline_avg = baseline_rows[metric].mean()

            # Skip if baseline is too small (prevents division issues)
            if abs(baseline_avg) < 0.1:
                continue

            current_val = target_row[metric]
            change_pct = ((current_val - baseline_avg) / baseline_avg) * 100

            # CAP extreme percentages to reasonable bounds
            change_pct = max(min(change_pct, 200), -100)

            # Calculate cost share for this dimension value
            dim_cost = target_row.get('cost', 0)
            cost_share = (dim_cost / total_target_cost * 100) if total_target_cost > 0 else 0

            # Only include if:
            # 1. Change is significant (>threshold)
            # 2. Has meaningful cost share (>5%) OR change is very large (>50%)
            if abs(change_pct) >= threshold and (cost_share >= 5 or abs(change_pct) >= 50):
                root_causes.append({
                    'dimension': dim.replace('_', ' ').title(),
                    'value': str(dim_value)[:30],
                    'change_pct': round(change_pct, 1),
                    'cost_share': round(cost_share, 1),
                    'current': round(current_val, 2),
                    'baseline': round(baseline_avg, 2),
                    'is_primary': False
                })

    # Sort by impact score: cost_share × abs(change_pct)
    root_causes.sort(key=lambda x: -(x['cost_share'] * abs(x['change_pct'])))

    # Mark primary driver
    if root_causes:
        root_causes[0]['is_primary'] = True

    return root_causes[:4]
