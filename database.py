"""
Database Connection and SQL Queries
Handles Trino connection and query building
"""

import pandas as pd
from typing import List
from trino.dbapi import connect
import streamlit as st


@st.cache_resource
def get_trino_connection():
    """Create cached Trino connection"""
    return connect(
        host="proddwhdpcluster.ryzebeyond.com",
        port=8060,
        user="dataproc",
        catalog="hive",
        schema="prod"
    )


def execute_query(query: str) -> pd.DataFrame:
    """Execute query and return DataFrame"""
    conn = get_trino_connection()
    cursor = conn.cursor()
    cursor.execute(query)
    columns = [desc[0] for desc in cursor.description]
    data = cursor.fetchall()
    return pd.DataFrame(data, columns=columns)


def build_daily_stats_query(advertiser_ids: List[int], start_date: str, end_date: str) -> str:
    """
    Build the Daily Stats query combining fact_publishers and fact_tracks

    Args:
        advertiser_ids: List of advertiser IDs to query
        start_date: Start date in 'YYYY-MM-DD' format
        end_date: End date in 'YYYY-MM-DD' format

    Returns:
        SQL query string
    """
    advertiser_list = ", ".join(str(id) for id in advertiser_ids)

    return f"""
    WITH publisher_data AS (
        SELECT
            sd.name as s_advertiser_name,
            adv.name as advertiser_name,
            a.name as account_name,
            pu.name as publisher_name,
            p.stats_date_tz,
            CAST(year(p.stats_date_tz) AS VARCHAR) || lpad(CAST(week_of_year(p.stats_date_tz) AS VARCHAR), 2, '0') AS week,
            format_datetime(p.stats_date_tz, 'YYYYMM') AS month,
            c.campaign_quality,
            REPLACE(REGEXP_EXTRACT(p.sid, 'page=([^&]+)'), 'page=', '') AS page,
            c.segment as campaign_segment,
            c.campaign_name,
            ag.ad_group_name,
            p.device,
            p.keyword_name,
            p.match_type_four as match_type,
            SUM(p.impressions) as impressions,
            SUM(p.clicks) as clicks,
            SUM(p.cost) as cost,
            0.0 as revenue,
            0 as lead,
            0 as sale,
            0 as approved_leads,
            0 as approved_sales,
            0 as click_out,
            0 as adjustment,
            AVG(p.search_absolute_top_impression_share) as search_absolute_top_impression_share,
            0 as qualified_lead,
            AVG(p.search_impression_share) as search_impression_share,
            0 as call,
            0 as canceled_lead
        FROM hive.prod.fact_publishers p
        LEFT JOIN hive.bo.advertisers sd ON p.advertiser_id = sd.id
        LEFT JOIN hive.bo.advertisers adv ON p.advertiser_id = adv.id
        LEFT JOIN hive.bo.accounts a ON a.source_account_id = p.account_id
        LEFT JOIN hive.bo.account_campaigns c ON p.campaign_id = c.campaign_id
        LEFT JOIN hive.bo.account_campaign_adgroups ag ON p.campaign_id = ag.campaign_id AND p.ad_group_id = ag.ad_group_id
        LEFT JOIN hive.bo.publishers pu ON p.publisher_id = pu.id
        WHERE p.stats_date_tz >= DATE '{start_date}'
            AND p.stats_date_tz <= DATE '{end_date}'
            AND p.advertiser_id IN ({advertiser_list})
            AND (p.impressions <> 0 OR p.clicks <> 0 OR p.cost <> 0)
        GROUP BY 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    ),
    tracks_data AS (
        SELECT
            sd.name as s_advertiser_name,
            sd.name as advertiser_name,
            a.name as account_name,
            CASE
                WHEN t.network = 'SEO' THEN 'SEO'
                WHEN t.network = 'Branding Package' THEN 'Branding Package'
                ELSE COALESCE(pu.name, 'Unknown')
            END AS publisher_name,
            t.stats_date_tz,
            CAST(year(t.stats_date_tz) AS VARCHAR) || lpad(CAST(week_of_year(t.stats_date_tz) AS VARCHAR), 2, '0') AS week,
            format_datetime(t.stats_date_tz, 'YYYYMM') AS month,
            cam.campaign_quality,
            REPLACE(REGEXP_EXTRACT(t.req_url, 'page=([^&]+)'), 'page=', '') AS page,
            cam.segment as campaign_segment,
            cam.campaign_name,
            ag.ad_group_name,
            t.display_device as device,
            t.keyword as keyword_name,
            t.match_type,
            0 as impressions,
            0 as clicks,
            0.0 as cost,
            SUM(t.commission_amount) as revenue,
            SUM(t.lead) as lead,
            SUM(t.sale) as sale,
            SUM(t.lead) - COALESCE(SUM(t.canceled_lead), 0) as approved_leads,
            SUM(t.sale) - COALESCE(SUM(t.cancel_sale), 0) as approved_sales,
            SUM(t.click_out) as click_out,
            SUM(t.adjustment) as adjustment,
            0.0 as search_absolute_top_impression_share,
            SUM(CASE WHEN t.event = 'QL' THEN 1 ELSE 0 END) as qualified_lead,
            0.0 as search_impression_share,
            SUM(t.call) as call,
            SUM(t.canceled_lead) as canceled_lead
        FROM hive.prod.fact_tracks t
        INNER JOIN hive.bo.advertisers sd ON t.s_advertiser_id = sd.id
        LEFT JOIN hive.bo.account_campaigns cam ON t.pub_campaign_id = cam.campaign_id
        LEFT JOIN hive.bo.account_campaign_adgroups ag ON t.pub_campaign_id = ag.campaign_id AND t.pub_ad_group_id = ag.ad_group_id
        LEFT JOIN hive.bo.accounts a ON t.pub_account_id = a.source_account_id
        LEFT JOIN hive.bo.publishers pu ON a.publisher_id = pu.id
        WHERE t.stats_date_tz >= DATE '{start_date}'
            AND t.stats_date_tz <= DATE '{end_date}'
            AND t.s_advertiser_id IN ({advertiser_list})
            AND t.passed_betterment = 1
            AND COALESCE(t.is_deleted, 0) = 0
            AND t.direct_in_click = 0
            AND t.direct_out_click = 0
        GROUP BY 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    ),
    combined AS (
        SELECT * FROM publisher_data
        UNION ALL
        SELECT * FROM tracks_data
    )
    SELECT
        s_advertiser_name,
        advertiser_name,
        account_name,
        publisher_name,
        stats_date_tz,
        week,
        month,
        campaign_quality,
        page,
        campaign_segment,
        campaign_name,
        ad_group_name,
        device,
        keyword_name,
        match_type,
        SUM(impressions) as impressions,
        SUM(clicks) as clicks,
        SUM(cost) as cost,
        SUM(revenue) as revenue,
        SUM(lead) as lead,
        SUM(sale) as sale,
        SUM(approved_leads) as approved_leads,
        SUM(approved_sales) as approved_sales,
        SUM(click_out) as click_out,
        SUM(adjustment) as adjustment,
        AVG(search_absolute_top_impression_share) as search_absolute_top_impression_share,
        SUM(qualified_lead) as qualified_lead,
        AVG(search_impression_share) as search_impression_share,
        SUM(call) as call,
        SUM(canceled_lead) as canceled_lead
    FROM combined
    GROUP BY 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
    HAVING SUM(impressions) > 0 OR SUM(clicks) > 0 OR SUM(cost) > 0 OR SUM(revenue) > 0 OR SUM(lead) > 0
    ORDER BY stats_date_tz DESC, cost DESC
    """
