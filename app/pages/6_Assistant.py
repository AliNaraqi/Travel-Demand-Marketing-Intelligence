from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP = Path(__file__).resolve().parents[1]
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import common

from src.agent.assistant import AnalyticsStore, answer

st.set_page_config(page_title="Assistant", layout="wide")
st.title("Analytics assistant")
st.caption("Answers come from approved tools. An optional local model is used only when TDMI_ENABLE_LLM=1.")
question = st.text_input("Question", "Which hotel type has stronger summer booking demand in the historical sample?")
if st.button("Ask", type="primary"):
    try:
        result = answer(question, store=AnalyticsStore())
    except FileNotFoundError as exc:
        st.info(str(exc))
    except Exception as exc:
        st.error(str(exc))
    else:
        st.write(result["observation"])
        if result.get("hypothesis"):
            st.write("Hypothesis: " + result["hypothesis"])
        if result.get("proposed_action"):
            st.write("Proposed action: " + result["proposed_action"])
        st.json(result["evidence"])
