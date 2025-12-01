"""
Anomaly Detection Agent - Streamlit UI
Main application file - imports from modular components
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from sklearn.tree import DecisionTreeClassifier, export_text

# Import from our modules
from config import VERTICALS
from database import execute_query, build_daily_stats_query
from processing import aggregate_daily, aggregate_by_dimension, format_metric_value
from detection import Anomaly, detect_anomalies, find_root_causes

# ============================================
# VISUALIZATION & UI CODE
# ============================================

def build_decision_tree_explanation(daily_df: pd.DataFrame, target_date: str) -> Dict:
    """
    Build a decision tree to explain anomalies with average values at each split.
    Returns tree structure with average metrics for each node.
    """
    if len(daily_df) < 5:
        return None

    # Features for the tree
    feature_cols = ['ROI', 'CPC', 'CPAL', 'SCTR', 'COTAL', 'cost', 'revenue',
                   'clicks', 'click_out', 'approved_leads']

    # Ensure all features exist
    feature_cols = [col for col in feature_cols if col in daily_df.columns]
    if not feature_cols:
        return None

    # Create target: is this the target date (1) or baseline (0)
    df_tree = daily_df.copy()
    df_tree['is_target'] = (df_tree['stats_date_tz'].astype(str) == target_date).astype(int)

    # Prepare features and target
    X = df_tree[feature_cols].fillna(0)
    y = df_tree['is_target']

    # Build decision tree (shallow to keep it interpretable)
    tree = DecisionTreeClassifier(max_depth=3, min_samples_split=2, min_samples_leaf=1, random_state=42)
    tree.fit(X, y)

    # Get tree structure with averages
    def get_node_info(tree_model, node_id, X_data, feature_names):
        """Extract node information including averages"""
        # Get samples at this node
        node_samples = tree_model.tree_.n_node_samples[node_id]

        # Calculate which samples go to this node by traversing from root
        # For simplicity, we'll approximate using the decision path
        if node_id == 0:
            mask = np.ones(len(X_data), dtype=bool)
        else:
            # Use decision_path to find samples at this node
            decision_path = tree_model.decision_path(X_data)
            mask = decision_path.toarray()[:, node_id].astype(bool)

        # Calculate averages for samples at this node
        node_data = X_data[mask]
        averages = {}
        if len(node_data) > 0:
            for col in feature_names:
                if col in X_data.columns:
                    averages[col] = float(node_data[col].mean())

        # Get split information
        feature_idx = tree_model.tree_.feature[node_id]
        threshold = tree_model.tree_.threshold[node_id]

        if feature_idx >= 0:  # Not a leaf
            feature_name = feature_names[feature_idx]
            return {
                'samples': int(node_samples),
                'feature': feature_name,
                'threshold': round(float(threshold), 2),
                'averages': averages,
                'is_leaf': False
            }
        else:
            return {
                'samples': int(node_samples),
                'averages': averages,
                'is_leaf': True
            }

    # Build tree structure
    tree_structure = {
        'feature_names': feature_cols,
        'tree_text': export_text(tree, feature_names=feature_cols, decimals=2),
        'root': get_node_info(tree, 0, X, feature_cols),
        'feature_importance': dict(zip(feature_cols, tree.feature_importances_))
    }

    # Get human-readable rules with averages
    rules = []
    tree_rules = export_text(tree, feature_names=feature_cols, decimals=2).split('\n')

    for i, line in enumerate(tree_rules):
        if '|---' in line and ('<=' in line or '>' in line):
            rules.append(line.strip())

    tree_structure['rules'] = rules[:10]  # Top 10 rules

    return tree_structure

# ============================================
# INTERACTIVE DIAGNOSTIC TREE
# ============================================

class DiagnosticNode:
    """Represents a node in the diagnostic decision tree"""
    def __init__(self, node_id, question, check_function=None, yes_node=None, no_node=None,
                 recommendation=None, node_type="decision"):
        self.node_id = node_id
        self.question = question
        self.check_function = check_function  # Function to analyze data
        self.yes_node = yes_node
        self.no_node = no_node
        self.recommendation = recommendation
        self.node_type = node_type  # "decision", "recommendation", "auto"

def analyze_specific_source(raw_df: pd.DataFrame, metric: str, target_date: str) -> Dict:
    """Check if increase/decrease is from specific source"""
    dimensions = ['account_name', 'device', 'campaign_quality', 'campaign_segment', 'page']
    results = {}

    target_df = raw_df[raw_df['stats_date_tz'].astype(str) == target_date]
    baseline_df = raw_df[raw_df['stats_date_tz'].astype(str) != target_date]

    total_target_cost = target_df['cost'].sum()

    for dim in dimensions:
        if dim not in raw_df.columns:
            continue

        target_grouped = target_df.groupby(dim).agg({'cost': 'sum', metric: 'mean'}).reset_index()
        baseline_grouped = baseline_df.groupby(dim).agg({'cost': 'sum', metric: 'mean'}).reset_index()

        merged = target_grouped.merge(baseline_grouped, on=dim, suffixes=('_target', '_baseline'))
        merged['change_pct'] = ((merged[f'{metric}_target'] - merged[f'{metric}_baseline']) / merged[f'{metric}_baseline'] * 100)
        merged['cost_share'] = (merged['cost_target'] / total_target_cost * 100)

        # Filter significant changes
        significant = merged[
            (merged['cost_share'] >= 10) &
            (abs(merged['change_pct']) >= 5)
        ].sort_values('cost_share', ascending=False)

        if not significant.empty:
            results[dim] = significant.to_dict('records')

    # Determine if specific source
    has_specific = any(
        len(records) > 0 and records[0].get('cost_share', 0) >= 50
        for records in results.values()
    )

    return {
        'is_specific': has_specific,
        'breakdown': results,
        'primary_driver': None if not has_specific else max(
            [(dim, records[0]) for dim, records in results.items() if records],
            key=lambda x: x[1]['cost_share']
        )
    }

def analyze_clicks_volume(daily_df: pd.DataFrame, target_date: str) -> Dict:
    """Analyze clicks volume change"""
    target_data = daily_df[daily_df['stats_date_tz'].astype(str) == target_date]
    baseline_data = daily_df[daily_df['stats_date_tz'].astype(str) != target_date]

    if target_data.empty or baseline_data.empty:
        return {'status': 'no_data'}

    target_clicks = target_data['clicks'].iloc[0]
    baseline_clicks = baseline_data['clicks'].mean()
    change_pct = ((target_clicks - baseline_clicks) / baseline_clicks * 100) if baseline_clicks > 0 else 0

    if abs(change_pct) < 5:
        status = 'stable'
    elif change_pct > 0:
        status = 'increased'
    else:
        status = 'decreased'

    return {
        'status': status,
        'target': int(target_clicks),
        'baseline': int(baseline_clicks),
        'change_pct': round(change_pct, 1)
    }

def analyze_sctr_change(daily_df: pd.DataFrame, target_date: str) -> Dict:
    """Analyze SCTR (Site Click Through Rate) change"""
    target_data = daily_df[daily_df['stats_date_tz'].astype(str) == target_date]
    baseline_data = daily_df[daily_df['stats_date_tz'].astype(str) != target_date]

    if target_data.empty or baseline_data.empty or 'SCTR' not in daily_df.columns:
        return {'changed': False}

    target_sctr = target_data['SCTR'].iloc[0]
    baseline_sctr = baseline_data['SCTR'].mean()
    change_pct = ((target_sctr - baseline_sctr) / baseline_sctr * 100) if baseline_sctr > 0 else 0

    return {
        'changed': abs(change_pct) >= 5,
        'target': round(target_sctr, 1),
        'baseline': round(baseline_sctr, 1),
        'change_pct': round(change_pct, 1),
        'is_decrease': change_pct < 0
    }

def build_diagnostic_tree():
    """Build the complete diagnostic decision tree"""

    # CPC Increase Branch
    cpc_check_mix = DiagnosticNode(
        "cpc_check_mix",
        "Check if purchase mix changed (e.g., bought more 'best' than 'free', more desktop than mobile)",
        node_type="recommendation",
        recommendation="Examine and correct purchase mix if needed"
    )

    cpc_specific_investigation = DiagnosticNode(
        "cpc_specific_investigation",
        "Specific source investigation",
        node_type="recommendation",
        recommendation="Continue specific investigation and adjust prices for the identified source if needed"
    )

    cpc_broad_checks = DiagnosticNode(
        "cpc_broad_checks",
        "Broad diagnosis - Check multiple factors",
        node_type="recommendation",
        recommendation="""Check the following:
        1. Google Interface - Change history activity: Evaluate if changes were too extreme or insufficient
        2. Clicks volume: Continue investigation and adjust prices if needed
        3. Auction insights: If competition changed, consider price/budget adjustments
        4. Seasonality: If holiday/event, implement seasonality adjustments"""
    )

    cpc_is_specific = DiagnosticNode(
        "cpc_is_specific",
        "Is the CPC increase from a specific source?",
        check_function=lambda data: analyze_specific_source(data['raw_df'], 'CPC', data['target_date']),
        yes_node=cpc_specific_investigation,
        no_node=cpc_broad_checks
    )

    cpc_branch_start = DiagnosticNode(
        "cpc_branch_start",
        "Analyzing CPC increase source...",
        check_function=lambda data: analyze_specific_source(data['raw_df'], 'CPC', data['target_date']),
        yes_node=cpc_is_specific,
        no_node=cpc_check_mix
    )

    # Root decision
    root = DiagnosticNode(
        "root",
        "Starting ROAS Decline Investigation",
        node_type="auto",
        yes_node=cpc_branch_start  # Will route based on detected anomaly
    )

    return root

def find_node_by_id(root: DiagnosticNode, node_id: str) -> Optional[DiagnosticNode]:
    """Find a node in the tree by its ID"""
    if root.node_id == node_id:
        return root

    # Search in yes branch
    if root.yes_node:
        result = find_node_by_id(root.yes_node, node_id)
        if result:
            return result

    # Search in no branch
    if root.no_node:
        result = find_node_by_id(root.no_node, node_id)
        if result:
            return result

    return None

def render_diagnostic_node(node: DiagnosticNode, data: Dict, path: List[str]) -> str:
    """Render the current diagnostic node with data analysis"""

    html = f"""
    <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #1a1a2e; border-radius: 12px; padding: 20px; color: white; margin-bottom: 20px;">
    """

    # Show investigation path
    if path:
        html += f"""
        <div style="background: #16213e; padding: 15px; border-radius: 8px; margin-bottom: 20px;">
            <div style="color: #ffa502; font-size: 12px; text-transform: uppercase; margin-bottom: 10px;">Investigation Path</div>
            <div style="color: #c0c0c0; font-size: 14px;">
                {' → '.join(path)}
            </div>
        </div>
        """

    # Show current question/decision
    html += f"""
    <div style="background: #16213e; padding: 20px; border-radius: 8px; border: 2px solid #ffa502; margin-bottom: 20px;">
        <div style="color: #ffa502; font-size: 13px; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 10px;">
            {'📊 ANALYZING' if node.node_type == 'auto' else '❓ DECISION POINT' if node.node_type == 'decision' else '✅ RECOMMENDATION'}
        </div>
        <div style="font-size: 20px; font-weight: bold; color: white;">
            {node.question}
        </div>
    </div>
    """

    # Run data analysis if check_function exists
    analysis_result = None
    if node.check_function and 'raw_df' in data:
        try:
            analysis_result = node.check_function(data)
        except Exception as e:
            analysis_result = {'error': str(e)}

    # Display analysis results
    if analysis_result:
        html += """<div style="background: #0f0f1a; padding: 20px; border-radius: 8px; margin-bottom: 20px;">
            <div style="color: #2ed573; font-size: 14px; font-weight: bold; margin-bottom: 15px;">📊 Data Analysis Results</div>"""

        if 'is_specific' in analysis_result:
            # Specific source analysis
            if analysis_result['breakdown']:
                for dim, records in analysis_result['breakdown'].items():
                    if records:
                        html += f"""
                        <div style="margin-bottom: 15px;">
                            <div style="color: #888; font-size: 12px; text-transform: uppercase; margin-bottom: 8px;">By {dim.replace('_', ' ').title()}</div>
                        """
                        for record in records[:3]:  # Show top 3
                            change_color = "#ff4757" if record['change_pct'] > 0 else "#2ed573"
                            html += f"""
                            <div style="padding: 10px; background: #16213e; border-radius: 6px; margin-bottom: 8px;">
                                <div style="display: flex; justify-content: space-between;">
                                    <span style="color: #ffffff;">{record[dim]}</span>
                                    <span style="color: {change_color}; font-weight: bold;">{record['change_pct']:+.1f}%</span>
                                </div>
                                <div style="color: #888; font-size: 12px; margin-top: 4px;">
                                    {record['cost_share']:.0f}% of total spend
                                </div>
                            </div>
                            """
                        html += "</div>"

            if analysis_result['primary_driver']:
                dim, driver = analysis_result['primary_driver']
                html += f"""
                <div style="background: #2d1f2f; border-left: 4px solid #e94560; padding: 15px; border-radius: 6px; margin-top: 15px;">
                    <div style="color: #e94560; font-size: 13px; font-weight: bold; margin-bottom: 5px;">⚠️ PRIMARY DRIVER IDENTIFIED</div>
                    <div style="color: #ffffff; font-size: 15px;">
                        {dim.replace('_', ' ').title()}: <strong>{driver[dim]}</strong>
                    </div>
                    <div style="color: #c0c0c0; font-size: 13px; margin-top: 5px;">
                        {driver['cost_share']:.0f}% of spend · {driver['change_pct']:+.1f}% change
                    </div>
                </div>
                """

        if 'status' in analysis_result:
            # Clicks volume analysis
            status_color = {"increased": "#ff4757", "decreased": "#2ed573", "stable": "#ffa502"}
            status_emoji = {"increased": "📈", "decreased": "📉", "stable": "➡️"}
            html += f"""
            <div style="padding: 15px; background: #16213e; border-radius: 6px;">
                <div style="font-size: 16px; color: white; margin-bottom: 10px;">
                    {status_emoji.get(analysis_result['status'], '•')} Clicks Volume: <strong style="color: {status_color.get(analysis_result['status'], '#fff')}">{analysis_result['status'].upper()}</strong>
                </div>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px;">
                    <div>
                        <div style="color: #888; font-size: 12px;">Target</div>
                        <div style="color: #fff; font-size: 18px; font-weight: bold;">{analysis_result.get('target', 0):,}</div>
                    </div>
                    <div>
                        <div style="color: #888; font-size: 12px;">Baseline</div>
                        <div style="color: #fff; font-size: 18px; font-weight: bold;">{analysis_result.get('baseline', 0):,}</div>
                    </div>
                </div>
                <div style="color: {status_color.get(analysis_result['status'], '#fff')}; font-size: 14px; font-weight: bold; margin-top: 10px;">
                    Change: {analysis_result.get('change_pct', 0):+.1f}%
                </div>
            </div>
            """

        html += "</div>"

    # Show recommendation if this is a recommendation node
    if node.recommendation:
        html += f"""
        <div style="background: #1f2d2a; border-left: 4px solid #2ed573; padding: 20px; border-radius: 6px;">
            <div style="color: #2ed573; font-size: 14px; font-weight: bold; margin-bottom: 10px;">💡 RECOMMENDATIONS</div>
            <div style="color: #c0c0c0; font-size: 14px; line-height: 1.6; white-space: pre-line;">
                {node.recommendation}
            </div>
        </div>
        """

    html += "</div>"

    return html, analysis_result

# ============================================
# REPORT GENERATION
# ============================================

def format_metric_value(metric: str, value: float) -> str:
    """Format value based on metric type"""
    if metric in ['CPC', 'CPAL', 'CPL', 'CPOC', 'EPOC', 'EPAL', 'EPL', 'EPS', 'EPAS']:
        return f"${value:.2f}"
    elif metric in ['SCTR', 'COTAL', 'ALTAS', 'OCTL', 'ROI']:
        return f"{value:.1f}%"
    return f"{value:.2f}"

def generate_tree_visualization_html(tree_structure: Dict, daily_df: pd.DataFrame, target_date: str, primary_cpa: str) -> str:
    """Generate HTML visualization of decision tree with averages and visual tree structure"""
    if not tree_structure:
        return "<p>Not enough data to build decision tree</p>"

    # Get baseline and target averages for comparison
    target_data = daily_df[daily_df['stats_date_tz'].astype(str) == target_date]
    baseline_data = daily_df[daily_df['stats_date_tz'].astype(str) != target_date]

    target_avg = target_data[tree_structure['feature_names']].mean().to_dict() if not target_data.empty else {}
    baseline_avg = baseline_data[tree_structure['feature_names']].mean().to_dict() if not baseline_data.empty else {}

    html = f"""
    <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #1a1a2e; border-radius: 12px; padding: 20px; color: white;">
        <h3 style="margin-top: 0; color: #e94560;">🌳 Decision Tree Analysis</h3>
        <p style="color: #c0c0c0; font-size: 14px;">Understanding what makes the target date different from baseline</p>
        <p style="color: #ffa502; font-size: 13px; margin-top: -5px;">📍 Primary CPA Metric for this vertical: <strong>{primary_cpa}</strong></p>

        <div style="background: #16213e; padding: 20px; border-radius: 8px; margin: 20px 0;">
            <h4 style="margin-top: 0; color: #ffa502;">📊 Average Comparison</h4>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px;">
    """

    # Show key metrics comparison - highlight primary CPA
    key_metrics = ['ROI', 'CPAL', 'CPC', 'SCTR', 'COTAL']
    for metric in key_metrics:
        if metric in target_avg and metric in baseline_avg:
            target_val = target_avg[metric]
            baseline_val = baseline_avg[metric]
            change_pct = ((target_val - baseline_val) / baseline_val * 100) if baseline_val != 0 else 0

            color = "#2ed573" if change_pct > 0 else "#ff4757"
            if metric in ['CPC', 'CPAL', 'CPL']:  # Cost metrics - inverse logic
                color = "#ff4757" if change_pct > 0 else "#2ed573"

            # Highlight primary CPA metric
            border_style = "border: 2px solid #ffa502;" if metric == primary_cpa else ""
            cpa_badge = "<span style='background: #ffa502; color: #1a1a2e; padding: 2px 6px; border-radius: 3px; font-size: 9px; margin-left: 5px;'>CPA</span>" if metric == primary_cpa else ""

            html += f"""
                <div style="background: #0f0f1a; padding: 15px; border-radius: 6px; {border_style}">
                    <div style="color: #888; font-size: 11px; text-transform: uppercase;">{metric}{cpa_badge}</div>
                    <div style="font-size: 20px; font-weight: bold; color: white; margin: 5px 0;">
                        {format_metric_value(metric, target_val)}
                    </div>
                    <div style="font-size: 12px; color: #888;">
                        Baseline: {format_metric_value(metric, baseline_val)}
                    </div>
                    <div style="font-size: 14px; font-weight: bold; color: {color}; margin-top: 5px;">
                        {change_pct:+.1f}%
                    </div>
                </div>
            """

    html += """
            </div>
        </div>

        <div style="background: #16213e; padding: 20px; border-radius: 8px; margin: 20px 0;">
            <h4 style="margin-top: 0; color: #ffa502;">🎯 Feature Importance (What Matters Most)</h4>
            <div style="margin-top: 15px;">
    """

    # Sort features by importance
    sorted_features = sorted(tree_structure['feature_importance'].items(), key=lambda x: x[1], reverse=True)

    for feature, importance in sorted_features[:5]:
        if importance > 0.01:  # Only show meaningful features
            bar_width = int(importance * 100)
            cpa_badge = "<span style='background: #ffa502; color: #1a1a2e; padding: 2px 6px; border-radius: 3px; font-size: 9px; margin-left: 8px;'>PRIMARY CPA</span>" if feature == primary_cpa else ""
            html += f"""
                <div style="margin-bottom: 12px;">
                    <div style="display: flex; justify-content: space-between; margin-bottom: 5px;">
                        <span style="color: #ffffff; font-weight: 500;">{feature}{cpa_badge}</span>
                        <span style="color: #888;">{importance*100:.1f}%</span>
                    </div>
                    <div style="background: #0f0f1a; height: 8px; border-radius: 4px; overflow: hidden;">
                        <div style="background: linear-gradient(90deg, #e94560, #ff6b6b); height: 100%; width: {bar_width}%; transition: width 0.3s;"></div>
                    </div>
                </div>
            """

    # Create visual tree structure
    html += """
            </div>
        </div>

        <div style="background: #16213e; padding: 20px; border-radius: 8px;">
            <h4 style="margin-top: 0; color: #ffa502;">🌲 Visual Decision Tree</h4>
            <p style="color: #c0c0c0; font-size: 13px; margin-top: -5px;">Follow the path from top to bottom. Each decision splits the data into two branches.</p>
    """

    # Parse tree structure and create visual nodes
    html += parse_tree_to_visual(tree_structure, daily_df, target_date)

    html += """
        </div>
    </div>
    """

    return html

def parse_tree_to_visual(tree_structure: Dict, daily_df: pd.DataFrame, target_date: str) -> str:
    """Parse sklearn tree into visual HTML representation with clear branching"""
    tree_text = tree_structure['tree_text']
    lines = [line for line in tree_text.split('\n') if line.strip()]

    html = """<div style="background: #0f0f1a; padding: 20px; border-radius: 8px; margin-top: 15px;">"""

    # Build tree structure from lines
    tree_html, _ = parse_tree_node(lines, 0, 0, "ROOT")
    html += tree_html

    html += """</div>"""
    return html

def parse_tree_node(lines, index, depth, branch_label):
    """Recursively parse tree nodes"""
    if index >= len(lines):
        return "", index

    line = lines[index]
    indent = len(line) - len(line.lstrip('|').lstrip(' ').lstrip('-'))
    current_depth = indent // 4

    # Skip if this line is at a different depth than expected
    if current_depth < depth:
        return "", index

    html = ""
    margin_left = depth * 50

    # Branch indicator
    if branch_label != "ROOT":
        branch_color = "#2ed573" if "YES" in branch_label else "#ff4757"
        html += f"""
            <div style="margin-left: {margin_left-30}px; color: {branch_color}; font-size: 14px; font-weight: bold; margin-top: 10px; margin-bottom: 5px;">
                └─ {branch_label}
            </div>
        """

    # Parse current node
    if 'class:' in line:
        # Leaf node
        class_val = '1' if 'class: 1' in line else '0'
        if class_val == '1':
            label = "🎯 TARGET DATE PATTERN"
            bg_color = "#2d1f2f"
            border_color = "#e94560"
            description = "Days matching this pattern are similar to the target date (anomalous)"
        else:
            label = "✓ BASELINE PATTERN"
            bg_color = "#1f2d2a"
            border_color = "#2ed573"
            description = "Days matching this pattern are normal (baseline behavior)"

        html += f"""
            <div style="margin-left: {margin_left}px; margin-top: 10px; padding: 15px; background: {bg_color}; border-left: 4px solid {border_color}; border-radius: 6px; max-width: 400px;">
                <div style="font-weight: bold; color: {border_color}; font-size: 15px;">{label}</div>
                <div style="color: #c0c0c0; font-size: 12px; margin-top: 5px;">{description}</div>
            </div>
        """
        return html, index + 1

    elif '<=' in line or '>' in line:
        # Decision node
        if '<=' in line:
            parts = line.split('<=')
            operator = '≤'
        else:
            parts = line.split('>')
            operator = '>'

        feature = parts[0].strip().replace('|', '').replace('-', '').strip()
        threshold = parts[1].strip()

        html += f"""
            <div style="margin-left: {margin_left}px; margin-top: 10px; padding: 18px; background: #16213e; border: 2px solid #ffa502; border-radius: 8px; max-width: 400px;">
                <div style="color: #ffa502; font-size: 11px; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 8px;">❓ DECISION</div>
                <div style="font-weight: bold; color: white; font-size: 18px;">
                    Is {feature} {operator} {threshold}?
                </div>
            </div>
        """

        # Parse left child (YES/True branch)
        left_html, next_index = parse_tree_node(lines, index + 1, depth + 1, "✓ YES (True)")
        html += left_html

        # Parse right child (NO/False branch)
        right_html, next_index = parse_tree_node(lines, next_index, depth + 1, "✗ NO (False)")
        html += right_html

        return html, next_index

    return html, index + 1

# REPLACE YOUR generate_report_html function with this one
# This fixes the light colors - now uses dark theme with high contrast

def generate_report_html(anomalies: List[Anomaly], target_date: str, baseline_days: int) -> str:
    """Generate HTML report with dark theme and high contrast colors"""
    
    date_obj = datetime.strptime(target_date, '%Y-%m-%d')
    date_formatted = date_obj.strftime('%A, %B %d, %Y')
    
    html = f"""
    <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #1a1a2e; border-radius: 12px; overflow: hidden;">
        <div style="background: linear-gradient(135deg, #e94560 0%, #ff6b6b 100%); color: white; padding: 24px; border-radius: 12px 12px 0 0;">
            <h2 style="margin: 0; font-size: 24px;">📊 Daily Anomaly Report</h2>
            <p style="margin: 8px 0 0 0; opacity: 0.95; font-size: 16px;">{date_formatted}</p>
        </div>
    """
    
    if not anomalies:
        html += """
        <div style="background: #16213e; padding: 50px; text-align: center; border-radius: 0 0 12px 12px;">
            <span style="font-size: 56px;">✅</span>
            <h3 style="color: #00ff88; margin-top: 20px; font-size: 22px;">No Anomalies Detected</h3>
            <p style="color: #a0a0a0; font-size: 15px;">All metrics are within normal ranges.</p>
        </div>
        """
    else:
        # Executive Summary
        critical_count = len([a for a in anomalies if a.severity == "CRITICAL"])
        warning_count = len([a for a in anomalies if a.severity == "WARNING"])
        positive_count = len([a for a in anomalies if a.severity == "POSITIVE"])
        primary = anomalies[0]
        
        html += f"""
        <div style="background: #16213e; padding: 20px 24px; border-left: 5px solid #e94560;">
            <div style="color: #ffffff; font-size: 16px; font-weight: 600;">
                Executive Summary
            </div>
            <div style="color: #e0e0e0; margin-top: 8px; font-size: 15px;">
                Detected <strong style="color: #ffffff;">{len(anomalies)}</strong> anomalies 
                (<span style="color: #ff4757;">{critical_count} critical</span>, 
                <span style="color: #ffa502;">{warning_count} warnings</span>,
                <span style="color: #2ed573;">{positive_count} positive</span>)
            </div>
            <div style="color: #c0c0c0; margin-top: 8px; font-size: 14px;">
                Primary concern: <strong style="color: #ffffff;">{primary.metric_name}</strong> changed 
                <span style="color: {'#ff4757' if primary.severity != 'POSITIVE' else '#2ed573'}; font-weight: 700; font-size: 16px;">
                    {primary.change_pct:+.1f}%
                </span>
            </div>
        </div>
        """
        
        # Anomaly cards
        for anomaly in anomalies:
            if anomaly.severity == "CRITICAL":
                badge_bg = "#ff4757"
                badge_text = "#ffffff"
                card_bg = "#2d1f2f"
            elif anomaly.severity == "WARNING":
                badge_bg = "#ffa502"
                badge_text = "#1a1a2e"
                card_bg = "#2d2a1f"
            else:  # POSITIVE
                badge_bg = "#2ed573"
                badge_text = "#1a1a2e"
                card_bg = "#1f2d2a"
            
            badge_emoji = {"CRITICAL": "🔴", "WARNING": "🟠", "POSITIVE": "🟢"}[anomaly.severity]
            direction = "Increase" if anomaly.change_pct > 0 else "Decrease"
            
            html += f"""
            <div style="margin: 16px; border-radius: 10px; overflow: hidden; border: 1px solid #333;">
                <div style="background: {badge_bg}; color: {badge_text}; padding: 12px 18px; font-weight: 700; font-size: 14px;">
                    {badge_emoji} {anomaly.severity}: {anomaly.metric_name} {direction}
                </div>
                <div style="padding: 20px; background: {card_bg};">
                    <div style="display: flex; gap: 40px; margin-bottom: 12px;">
                        <div>
                            <span style="color: #888888; font-size: 12px; text-transform: uppercase;">Current</span>
                            <div style="font-size: 24px; font-weight: 700; color: #ffffff;">{format_metric_value(anomaly.metric_name, anomaly.current_value)}</div>
                        </div>
                        <div>
                            <span style="color: #888888; font-size: 12px; text-transform: uppercase;">Baseline ({baseline_days}d)</span>
                            <div style="font-size: 24px; font-weight: 500; color: #c0c0c0;">{format_metric_value(anomaly.metric_name, anomaly.baseline_value)}</div>
                        </div>
                        <div>
                            <span style="color: #888888; font-size: 12px; text-transform: uppercase;">Change</span>
                            <div style="font-size: 24px; font-weight: 700; color: {badge_bg};">
                                {'↑' if anomaly.change_pct > 0 else '↓'} {abs(anomaly.change_pct):.1f}%
                            </div>
                        </div>
                    </div>
            """
            
            if anomaly.root_causes:
                html += """<div style="border-top: 1px solid #444; padding-top: 16px; margin-top: 16px;">
                    <strong style="font-size: 12px; color: #999999; text-transform: uppercase; letter-spacing: 1px;">ROOT CAUSE BREAKDOWN</strong>
                    <ul style="margin: 12px 0 0 0; padding-left: 0; list-style: none;">"""
                for cause in anomaly.root_causes:
                    primary_badge = "<span style='background: #ff4757; color: white; padding: 2px 8px; border-radius: 4px; font-size: 10px; margin-left: 10px;'>PRIMARY</span>" if cause['is_primary'] else ""
                    cost_info = f" <span style='color: #999999;'>({cause.get('cost_share', 0):.0f}% spend)</span>" if cause.get('cost_share', 0) > 0 else ""
                    change_color = "#ff4757" if cause['change_pct'] < 0 else "#2ed573"
                    html += f"""<li style="margin: 8px 0; padding: 10px 14px; background: rgba(255,255,255,0.05); border-radius: 6px;">
                        <span style="color: #999999;">{cause['dimension']}:</span>
                        <strong style="color: #ffffff; margin-left: 6px;">{cause['value']}</strong>{cost_info}
                        <span style="color: {change_color}; font-weight: 700; margin-left: 12px;">
                            {cause['change_pct']:+.1f}%
                        </span>{primary_badge}
                    </li>"""
                html += "</ul></div>"
            
            html += "</div></div>"
    
    html += """
        <div style="background: #0f0f1a; color: #888888; padding: 14px; text-align: center; font-size: 12px;">
            Generated by Anomaly Detection Agent • Ryze Beyond
        </div>
    </div>
    """
    
    return html

# ============================================
# STREAMLIT APP
# ============================================

def main():
    st.set_page_config(
        page_title="Anomaly Detection - Ryze Beyond",
        page_icon="📊",
        layout="wide"
    )
    
    # Header
    st.markdown("""
        <div style="background: linear-gradient(135deg, #FF1E56 0%, #FF6B6B 100%); padding: 20px; border-radius: 10px; color: white; margin-bottom: 20px;">
            <h1 style="margin: 0;">📊 Anomaly Detection Agent</h1>
            <p style="margin: 5px 0 0 0; opacity: 0.9;">Morning Routine - Real Trino Data</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Sidebar Controls
    st.sidebar.header("⚙️ Configuration")
    
    # Vertical selection
    vertical_key = st.sidebar.selectbox(
        "Select Vertical",
        options=list(VERTICALS.keys()),
        format_func=lambda x: VERTICALS[x]["name"]
    )
    vertical_config = VERTICALS[vertical_key]

    # Advertiser selection
    st.sidebar.subheader("📊 Advertiser Selection")

    # Check if vertical has advertiser_details for better display
    if 'advertiser_details' in vertical_config:
        # Create options with names
        advertiser_options = {
            adv_id: vertical_config['advertiser_details'][adv_id]
            for adv_id in vertical_config['advertiser_ids']
        }

        selected_advertisers = st.sidebar.multiselect(
            "Select Advertisers",
            options=list(advertiser_options.keys()),
            default=list(advertiser_options.keys()),  # All selected by default
            format_func=lambda x: advertiser_options[x]
        )
    else:
        # Fallback: just show IDs
        selected_advertisers = st.sidebar.multiselect(
            "Select Advertisers",
            options=vertical_config['advertiser_ids'],
            default=vertical_config['advertiser_ids'],
            format_func=lambda x: f"Advertiser {x}"
        )

    # Show summary
    st.sidebar.info(f"""
    **Selected:** {len(selected_advertisers)} of {len(vertical_config['advertiser_ids'])} advertisers
    **Primary CPA Metric:** {vertical_config['primary_cpa_metric']}
    """)

    # Validation
    if not selected_advertisers:
        st.sidebar.error("⚠️ Please select at least one advertiser")

    # Date picker
    target_date = st.sidebar.date_input(
        "Target Date to Analyze",
        value=datetime.now() - timedelta(days=1),
        max_value=datetime.now() - timedelta(days=1)
    )
    
    # Baseline days
    baseline_days = st.sidebar.slider(
        "Baseline Days",
        min_value=7,
        max_value=30,
        value=13,
        help="Number of days to use as baseline for comparison"
    )
    
    # Threshold
    threshold = st.sidebar.slider(
        "Anomaly Threshold (%)",
        min_value=1,
        max_value=20,
        value=5,
        help="Minimum percentage change to flag as anomaly"
    )
    
    # Run button
    if st.sidebar.button("🔍 Run Analysis", type="primary", use_container_width=True):

        # Validate advertiser selection
        if not selected_advertisers:
            st.error("⚠️ Please select at least one advertiser before running analysis")
            st.stop()

        # Calculate date range
        end_date = target_date
        start_date = target_date - timedelta(days=baseline_days)

        with st.spinner(f"Querying Trino for {vertical_config['name']} ({len(selected_advertisers)} advertisers)..."):
            try:
                # Build and execute query with SELECTED advertisers
                query = build_daily_stats_query(
                    advertiser_ids=selected_advertisers,  # Use selected instead of all
                    start_date=start_date.strftime('%Y-%m-%d'),
                    end_date=end_date.strftime('%Y-%m-%d')
                )
                
                raw_df = execute_query(query)
                
                if raw_df.empty:
                    st.warning("No data returned from query. Check date range and advertiser IDs.")
                    st.stop()
                
                st.success(f"Loaded {len(raw_df):,} rows from Trino")
                
                # Store in session state
                st.session_state['raw_df'] = raw_df
                st.session_state['target_date'] = target_date.strftime('%Y-%m-%d')
                st.session_state['baseline_days'] = baseline_days
                st.session_state['threshold'] = threshold
                st.session_state['vertical_name'] = vertical_config['name']
                st.session_state['primary_cpa_metric'] = vertical_config['primary_cpa_metric']
                st.session_state['selected_advertisers'] = selected_advertisers
                
            except Exception as e:
                st.error(f"Database error: {e}")
                st.stop()
    
    # Display results
    if 'raw_df' in st.session_state:
        raw_df = st.session_state['raw_df']
        target_date_str = st.session_state['target_date']
        baseline_days = st.session_state['baseline_days']
        threshold = st.session_state['threshold']
        
        # Calculate daily summary
        daily_df = aggregate_daily(raw_df)
        
        # Detect anomalies
        anomalies = detect_anomalies(daily_df, target_date_str, threshold)
        
        # Add root causes
        for anomaly in anomalies:
            anomaly.root_causes = find_root_causes(raw_df, anomaly.metric_name, target_date_str)

        # Build decision tree explanation
        tree_structure = build_decision_tree_explanation(daily_df, target_date_str)

        # Initialize diagnostic wizard state
        if 'diagnostic_node' not in st.session_state:
            st.session_state['diagnostic_node'] = 'root'
            st.session_state['diagnostic_path'] = []

        # Create tabs
        tab1, tab2, tab3, tab4, tab5 = st.tabs(["📋 Anomaly Report", "🔍 Diagnostic Wizard", "🌳 Decision Tree", "📊 Daily KPIs", "📈 Raw Data"])
        
        with tab1:
            report_html = generate_report_html(anomalies, target_date_str, baseline_days)
            # Use st.html() for Streamlit 1.33+ or fall back to markdown
            if hasattr(st, 'html'):
                st.html(report_html)
            else:
                st.markdown(report_html, unsafe_allow_html=True)

        with tab2:
            st.subheader("🔍 Interactive Diagnostic Wizard")
            st.markdown("Follow the guided investigation process with auto-populated data from your anomaly detection.")

            # Build diagnostic tree
            root_node = build_diagnostic_tree()

            # Get current node
            current_node_id = st.session_state.get('diagnostic_node', 'root')
            investigation_path = st.session_state.get('diagnostic_path', [])

            # Find current node in tree
            current_node = find_node_by_id(root_node, current_node_id)
            if not current_node:
                # Reset to root if node not found
                current_node = root_node
                st.session_state['diagnostic_node'] = 'root'

            # Prepare data for analysis
            diagnostic_data = {
                'raw_df': raw_df,
                'daily_df': daily_df,
                'target_date': target_date_str,
                'anomalies': anomalies
            }

            # Render current node
            node_html, analysis = render_diagnostic_node(current_node, diagnostic_data, investigation_path)

            # Display HTML
            if hasattr(st, 'html'):
                st.html(node_html)
            else:
                st.markdown(node_html, unsafe_allow_html=True)

            # Navigation buttons
            col1, col2, col3 = st.columns([1, 1, 1])

            with col1:
                if current_node.yes_node and st.button("✓ YES / Continue", type="primary", use_container_width=True):
                    st.session_state['diagnostic_path'].append(current_node.question[:50])
                    st.session_state['diagnostic_node'] = current_node.yes_node.node_id
                    st.rerun()

            with col2:
                if current_node.no_node and st.button("✗ NO / Alternative Path", use_container_width=True):
                    st.session_state['diagnostic_path'].append(current_node.question[:50])
                    st.session_state['diagnostic_node'] = current_node.no_node.node_id
                    st.rerun()

            with col3:
                if st.button("🔄 Restart Investigation", use_container_width=True):
                    st.session_state['diagnostic_node'] = 'root'
                    st.session_state['diagnostic_path'] = []
                    st.rerun()

            # Show auto-suggestion if available
            if analysis and 'is_specific' in analysis:
                if analysis['is_specific']:
                    st.success("💡 **Auto-Suggestion:** Data indicates a **specific source** is driving the change. Recommend selecting 'YES'.")
                else:
                    st.info("💡 **Auto-Suggestion:** Change appears **broad** across sources. Recommend selecting 'NO' for broad diagnosis.")

        with tab3:
            st.subheader("Decision Tree Analysis")
            if tree_structure:
                # Get primary CPA metric for this vertical
                primary_cpa = st.session_state.get('primary_cpa_metric', 'CPAL')
                tree_html = generate_tree_visualization_html(tree_structure, daily_df, target_date_str, primary_cpa)
                if hasattr(st, 'html'):
                    st.html(tree_html)
                else:
                    st.markdown(tree_html, unsafe_allow_html=True)

                st.info("""
                **How to read this:**
                - **Average Comparison** shows target date vs baseline average for key metrics (Primary CPA is highlighted)
                - **Feature Importance** ranks which metrics best distinguish the target date from baseline
                - **Visual Decision Tree** shows the decision path from top to bottom:
                  - Each box is a decision point (e.g., "click_out ≤ 1468")
                  - Follow "⬇ YES" if condition is true, "⬇ NO" if false
                  - Ends at either 🎯 TARGET PATTERN (anomalous) or ✓ BASELINE PATTERN (normal)
                """)
            else:
                st.warning("Not enough data to build decision tree (need at least 5 days)")

        with tab4:
            st.subheader("Daily KPIs Summary")

            # Calculate baseline averages (excluding target date)
            baseline_df = daily_df[daily_df['stats_date_tz'].astype(str) != target_date_str]
            baseline_avg = baseline_df[['cost', 'revenue', 'clicks', 'click_out',
                                        'approved_leads', 'CPC', 'SCTR', 'COTAL', 'CPAL', 'ROI']].mean()

            # Format for display with percentage changes
            display_df = daily_df.copy()
            display_df['stats_date_tz'] = pd.to_datetime(display_df['stats_date_tz']).dt.strftime('%Y-%m-%d')

            # Create formatted columns with +/- % for target date
            cols = ['stats_date_tz', 'cost', 'revenue', 'clicks', 'click_out',
                    'approved_leads', 'CPC', 'SCTR', 'COTAL', 'CPAL', 'ROI']

            # Cost metrics: increase = bad (red), decrease = good (green)
            cost_metrics = ['cost', 'CPC', 'CPAL']
            # Performance metrics: increase = good (green), decrease = bad (red)
            performance_metrics = ['revenue', 'ROI', 'SCTR', 'COTAL', 'clicks', 'click_out', 'approved_leads']

            # Function to format with colored percentage change
            def format_with_change(row, col, baseline_val, format_str):
                value = row[col]
                if row['stats_date_tz'] == target_date_str and baseline_val > 0:
                    change_pct = ((value - baseline_val) / baseline_val) * 100
                    sign = '+' if change_pct >= 0 else ''

                    # Determine color based on metric type
                    if col in cost_metrics:
                        # For cost metrics: increase is bad, decrease is good
                        color = '🔴' if change_pct > 0 else '🟢'
                    elif col in performance_metrics:
                        # For performance metrics: increase is good, decrease is bad
                        color = '🟢' if change_pct > 0 else '🔴'
                    else:
                        color = ''

                    return f"{format_str.format(value)} {color}{sign}{change_pct:.1f}%"
                else:
                    return format_str.format(value)

            # Apply formatting with changes
            display_formatted = display_df.copy()
            for col in ['cost', 'revenue', 'clicks', 'click_out', 'approved_leads', 'CPC', 'SCTR', 'COTAL', 'CPAL', 'ROI']:
                if col in baseline_avg:
                    if col in ['cost', 'revenue']:
                        display_formatted[col] = display_formatted.apply(
                            lambda row, c=col: format_with_change(row, c, baseline_avg[c], '${:,.0f}'), axis=1)
                    elif col in ['clicks', 'click_out', 'approved_leads']:
                        display_formatted[col] = display_formatted.apply(
                            lambda row, c=col: format_with_change(row, c, baseline_avg[c], '{:,.0f}'), axis=1)
                    elif col == 'CPC' or col == 'CPAL':
                        display_formatted[col] = display_formatted.apply(
                            lambda row, c=col: format_with_change(row, c, baseline_avg[c], '${:.2f}'), axis=1)
                    elif col in ['SCTR', 'COTAL', 'ROI']:
                        display_formatted[col] = display_formatted.apply(
                            lambda row, c=col: format_with_change(row, c, baseline_avg[c], '{:.1f}%'), axis=1)

            st.dataframe(
                display_formatted[cols],
                width='stretch',
                height=400
            )
            
            # Charts
            col1, col2 = st.columns(2)
            with col1:
                st.line_chart(display_df.set_index('stats_date_tz')['CPC'])
            with col2:
                st.line_chart(display_df.set_index('stats_date_tz')['CPAL'])

        with tab5:
            st.subheader(f"Raw Data ({len(raw_df):,} rows)")
            st.dataframe(raw_df.head(500), width='stretch', height=400)
            
            # Download
            csv = raw_df.to_csv(index=False)
            st.download_button(
                "📥 Download Full Data as CSV",
                csv,
                f"anomaly_data_{target_date_str}.csv",
                "text/csv"
            )
    
    else:
        st.info("👈 Select a vertical, date, and click 'Run Analysis' to start")

if __name__ == "__main__":
    main()