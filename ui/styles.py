"""Custom CSS styling for the RESQ-AI Emergency Operations Centre UI."""

from __future__ import annotations

import streamlit as st


def inject_eoc_styles() -> None:
    """Inject dark navy & blue Emergency Operations Centre styling."""
    st.markdown(
        """
        <style>
        /* Main container spacing */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        /* EOC Header Banner */
        .eoc-header {
            background: linear-gradient(135deg, #0B192C 0%, #102A4C 60%, #0E3A5C 100%);
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-radius: 12px;
            padding: 1.15rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
        }
        .eoc-title {
            font-size: 1.55rem;
            font-weight: 700;
            color: #F8FAFC;
            letter-spacing: 0.03em;
            margin: 0;
        }
        .eoc-subtitle {
            font-size: 0.88rem;
            color: #94A3B8;
            margin-top: 0.25rem;
            margin-bottom: 0;
        }
        /* Mode Pill */
        .mode-badge-mock {
            display: inline-block;
            background: rgba(245, 158, 11, 0.16);
            color: #FBBF24;
            border: 1px solid rgba(245, 158, 11, 0.45);
            border-radius: 999px;
            padding: 0.2rem 0.7rem;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.04em;
        }
        .mode-badge-live {
            display: inline-block;
            background: rgba(16, 185, 129, 0.16);
            color: #34D399;
            border: 1px solid rgba(16, 185, 129, 0.45);
            border-radius: 999px;
            padding: 0.2rem 0.7rem;
            font-size: 0.74rem;
            font-weight: 600;
        }
        /* Metric Card */
        .kpi-card {
            background: #0D1B2E;
            border: 1px solid rgba(56, 189, 248, 0.18);
            border-radius: 10px;
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.6rem;
        }
        .kpi-label {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.6rem;
            font-weight: 700;
            color: #F1F5F9;
            line-height: 1.15;
        }
        .kpi-sub {
            font-size: 0.76rem;
            color: #38BDF8;
            margin-top: 0.2rem;
        }
        /* Priority Badges */
        .prio-high {
            background: rgba(239, 68, 68, 0.2);
            color: #FCA5A5;
            border: 1px solid #EF4444;
            padding: 0.18rem 0.6rem;
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.78rem;
        }
        .prio-medium {
            background: rgba(245, 158, 11, 0.2);
            color: #FDE68A;
            border: 1px solid #F59E0B;
            padding: 0.18rem 0.6rem;
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.78rem;
        }
        .prio-low {
            background: rgba(34, 197, 94, 0.2);
            color: #86EFAC;
            border: 1px solid #22C55E;
            padding: 0.18rem 0.6rem;
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.78rem;
        }
        /* Disclaimer Box */
        .disclaimer-box {
            background: rgba(239, 68, 68, 0.10);
            border-left: 4px solid #F59E0B;
            border-radius: 6px;
            padding: 0.85rem 1rem;
            color: #E2E8F0;
            font-size: 0.85rem;
            margin: 0.75rem 0;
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
