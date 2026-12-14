"""AI System Guardian - application entry point.

Start it with:   streamlit run app.py

This file sets up the page, the sidebar and the navigation. Each page of the
dashboard lives in the ``pages`` folder.
"""

import streamlit as st

# set_page_config must be the very first Streamlit command.
st.set_page_config(
    page_title="AI System Guardian",
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src import ui_components as ui  # noqa: E402  (import after set_page_config on purpose)

ui.init_session()
ui.inject_css()
ui.render_sidebar()

navigation = st.navigation(
    [
        st.Page("pages/1_Overview.py", title="Overview", icon=":material/dashboard:", default=True),
        st.Page("pages/2_Model_Lab.py", title="Model Lab", icon=":material/science:"),
        st.Page("pages/3_Live_Monitor.py", title="Live Monitor", icon=":material/monitor_heart:"),
        st.Page("pages/4_Data_Explorer.py", title="Data Explorer", icon=":material/table_chart:"),
        st.Page("pages/5_System_Information.py", title="System Information", icon=":material/info:"),
    ]
)
navigation.run()
