"""
Data Processing and Metrics Calculation
Handles metric calculations and data aggregations
"""

import pandas as pd
import numpy as np


def calculate_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate all performance metrics from raw data

    Metrics calculated:
    - ROI: Return on Investment
    - CPC: Cost Per Click
    - SCTR: Site Click Through Rate
    - CPOC: Cost Per Outbound Click
    - EPOC: Earnings Per Outbound Click
    - COTAL: Click Out to Approved Lead %
    - CPAL: Cost Per Approved Lead
    - EPAL: Earnings Per Approved Lead
    - ALTAS: Approved Lead to Approved Sale %
    - EPAS: Earnings Per Approved Sale
    - And more...
    """
    df = df.copy()

    # Ensure numeric types
    numeric_cols = ['impressions', 'clicks', 'cost', 'revenue', 'lead', 'sale',
                    'approved_leads', 'approved_sales', 'click_out', 'canceled_lead']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    # Calculate metrics
    df['ROI'] = np.where(df['cost'] > 0, (df['revenue'] / df['cost'] * 100).round(1), 0)
    df['CPC'] = np.where(df['clicks'] > 0, (df['cost'] / df['clicks']).round(2), 0)
    df['SCTR'] = np.where(df['clicks'] > 0, (df['click_out'] / df['clicks'] * 100).round(1), 0)
    df['CPOC'] = np.where(df['click_out'] > 0, (df['cost'] / df['click_out']).round(2), 0)
    df['EPOC'] = np.where(df['click_out'] > 0, (df['revenue'] / df['click_out']).round(2), 0)
    df['COTAL'] = np.where(df['click_out'] > 0, (df['approved_leads'] / df['click_out'] * 100).round(1), 0)
    df['CPAL'] = np.where(df['approved_leads'] > 0, (df['cost'] / df['approved_leads']).round(2), 0)
    df['EPAL'] = np.where(df['approved_leads'] > 0, (df['revenue'] / df['approved_leads']).round(2), 0)
    df['ALTAS'] = np.where(df['approved_leads'] > 0, (df['approved_sales'] / df['approved_leads'] * 100).round(1), 0)
    df['EPAS'] = np.where(df['approved_sales'] > 0, (df['revenue'] / df['approved_sales']).round(2), 0)
    df['EPS'] = np.where(df['sale'] > 0, (df['revenue'] / df['sale']).round(2), 0)
    df['CPL'] = np.where(df['lead'] > 0, (df['cost'] / df['lead']).round(2), 0)
    df['EPL'] = np.where(df['lead'] > 0, (df['revenue'] / df['lead']).round(2), 0)
    df['OCTL'] = np.where(df['click_out'] > 0, (df['lead'] / df['click_out'] * 100).round(1), 0)

    return df


def aggregate_daily(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate data by date (daily summary)

    Args:
        df: Raw data with stats_date_tz column

    Returns:
        DataFrame aggregated by date with calculated metrics
    """
    daily = df.groupby('stats_date_tz').agg({
        'impressions': 'sum',
        'clicks': 'sum',
        'cost': 'sum',
        'revenue': 'sum',
        'lead': 'sum',
        'sale': 'sum',
        'approved_leads': 'sum',
        'approved_sales': 'sum',
        'click_out': 'sum',
        'canceled_lead': 'sum'
    }).reset_index()

    return calculate_metrics(daily)


def aggregate_by_dimension(df: pd.DataFrame, dimension: str) -> pd.DataFrame:
    """
    Aggregate data by a specific dimension (account, device, campaign, etc.)

    Args:
        df: Raw data
        dimension: Column name to group by (e.g., 'account_name', 'device')

    Returns:
        DataFrame aggregated by date and dimension with metrics
    """
    if dimension not in df.columns:
        return pd.DataFrame()

    grouped = df.groupby(['stats_date_tz', dimension]).agg({
        'impressions': 'sum',
        'clicks': 'sum',
        'cost': 'sum',
        'revenue': 'sum',
        'lead': 'sum',
        'sale': 'sum',
        'approved_leads': 'sum',
        'approved_sales': 'sum',
        'click_out': 'sum',
        'canceled_lead': 'sum'
    }).reset_index()

    return calculate_metrics(grouped)


def format_metric_value(metric: str, value: float) -> str:
    """
    Format metric value for display

    Args:
        metric: Metric name (e.g., 'CPC', 'ROI')
        value: Numeric value

    Returns:
        Formatted string (e.g., '$2.50', '150.5%')
    """
    if metric in ['CPC', 'CPAL', 'CPL', 'CPOC', 'EPOC', 'EPAL', 'EPL', 'EPS', 'EPAS']:
        return f"${value:.2f}"
    elif metric in ['SCTR', 'COTAL', 'ALTAS', 'OCTL', 'ROI']:
        return f"{value:.1f}%"
    return f"{value:.2f}"
