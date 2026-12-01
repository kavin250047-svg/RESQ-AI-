"""Custom CSS styling for RESQ-AI Streamlit UI matching EOC Command v2.0."""

from __future__ import annotations

import streamlit as st


def inject_eoc_styles() -> None:
    """Inject dark obsidian/navy EOC Command v2.0 styling into Streamlit."""
    st.markdown(
        """
        <style>
        /* Root & Main Canvas */
        .stApp {
            background-color: #050C18;
            color: #F1F5F9;
        }
        section[data-testid="stSidebar"] {
            background-color: #071121;
            border-right: 1px solid rgba(56, 189, 248, 0.18);
        }
        .block-container {
            padding-top: 1.15rem;
            padding-bottom: 2rem;
            max-width: 100%;
        }

        /* Sidebar Brand */
        .eoc-brand {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            padding-bottom: 0.85rem;
            margin-bottom: 0.75rem;
            border-bottom: 1px solid rgba(56, 189, 248, 0.18);
        }
        .eoc-brand-mark {
            width: 38px;
            height: 38px;
            border-radius: 9px;
            background: linear-gradient(135deg, #0284C7, #38BDF8);
            display: grid;
            place-items: center;
            font-weight: 700;
            font-size: 1.15rem;
            color: #04101D;
        }
        .eoc-brand-title { font-weight: 700; font-size: 1.05rem; color: #F1F5F9; letter-spacing: 0.04em; }
        .eoc-brand-sub { font-size: 0.75rem; color: #38BDF8; font-family: monospace; }

        /* Top Telemetry Bar */
        .eoc-topbar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.75rem;
            background: #0B172A;
            border: 1px solid rgba(56, 189, 248, 0.18);
            border-radius: 12px;
            padding: 0.8rem 1.15rem;
            margin-bottom: 1rem;
        }
        .eoc-topbar-left {
            display: flex;
            align-items: center;
            gap: 0.7rem;
            flex-wrap: wrap;
        }
        .eoc-view-title {
            font-size: 1.2rem;
            font-weight: 600;
            color: #F1F5F9;
            margin: 0;
        }
        .pill-live {
            background: rgba(16, 185, 129, 0.16);
            color: #34D399;
            border: 1px solid rgba(16, 185, 129, 0.4);
            font-family: monospace;
            font-size: 0.72rem;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-weight: 600;
        }
        .pill-info {
            background: rgba(56, 189, 248, 0.14);
            color: #7DD3FC;
            border: 1px solid rgba(56, 189, 248, 0.35);
            font-family: monospace;
            font-size: 0.72rem;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-weight: 600;
        }
        .weather-chip {
            font-size: 0.8rem;
            color: #E2E8F0;
            background: #102038;
            border: 1px solid rgba(56, 189, 248, 0.18);
            padding: 0.38rem 0.78rem;
            border-radius: 8px;
        }

        /* KPI Cards */
        .kpi-card {
            background: #0B172A;
            border: 1px solid rgba(56, 189, 248, 0.18);
            border-radius: 10px;
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.5rem;
        }
        .kpi-card-alert {
            border-color: rgba(239, 68, 68, 0.45);
        }
        .kpi-label {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            margin-bottom: 0.2rem;
        }
        .kpi-value {
            font-size: 1.75rem;
            font-weight: 700;
            color: #F1F5F9;
            line-height: 1.15;
        }
        .kpi-sub {
            font-size: 0.76rem;
            color: #38BDF8;
            margin-top: 0.22rem;
        }

        /* Agent & Section Cards */
        .eoc-panel {
            background: #0B172A;
            border: 1px solid rgba(56, 189, 248, 0.18);
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            margin-bottom: 0.85rem;
        }
        .eoc-card {
            background: #102038;
            border: 1px solid rgba(56, 189, 248, 0.18);
            border-radius: 9px;
            padding: 0.8rem 0.95rem;
            margin-bottom: 0.65rem;
        }
        .eoc-card-title {
            font-weight: 600;
            color: #38BDF8;
            font-size: 0.86rem;
            margin-bottom: 0.35rem;
        }

        /* Priority Badges */
        .prio-high {
            background: rgba(239, 68, 68, 0.2);
            color: #FCA5A5;
            border: 1px solid #EF4444;
            padding: 0.18rem 0.6rem;
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.76rem;
        }
        .prio-medium {
            background: rgba(245, 158, 11, 0.2);
            color: #FDE68A;
            border: 1px solid #F59E0B;
            padding: 0.18rem 0.6rem;
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.76rem;
        }
        .prio-low {
            background: rgba(16, 185, 129, 0.2);
            color: #6EE7B7;
            border: 1px solid #10B981;
            padding: 0.18rem 0.6rem;
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.76rem;
        }

        /* Disclaimer Box */
        .disclaimer-box {
            background: rgba(245, 158, 11, 0.12);
            border-left: 4px solid #F59E0B;
            border-radius: 8px;
            padding: 0.85rem 1rem;
            color: #E2E8F0;
            font-size: 0.85rem;
            margin: 0.5rem 0 0.9rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def priority_badge_html(priority: str) -> str:
    """Return an HTML badge for High, Medium, or Low priority."""
    cls = {
        "High": "prio-high",
        "Medium": "prio-medium",
        "Low": "prio-low",
    }.get(priority, "prio-medium")
    return f'<span class="{cls}">{priority.upper()} PRIORITY</span>'
