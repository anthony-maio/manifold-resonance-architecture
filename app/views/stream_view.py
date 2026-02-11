import streamlit as st


def render_inquiry_stream(history: list[dict]) -> None:
    if not history:
        st.info("No exploration history yet. Seed a concept to begin.")
        return

    for i, entry in enumerate(reversed(history)):
        with st.container():
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"**Cycle {len(history) - i}:** {entry['concept']}")
                st.markdown(f"*Inquiry:* {entry.get('inquiry', 'N/A')}")
            with col2:
                stress = entry.get("stress_score", 0)
                color = "#ef4444" if stress > 0.7 else "#eab308" if stress > 0.4 else "#3b82f6"
                st.markdown(
                    f"<div style='text-align:center'>"
                    f"<span style='font-size:2em;color:{color}'>{stress:.2f}</span>"
                    f"<br><small>stress</small></div>",
                    unsafe_allow_html=True,
                )
                tensions = entry.get("num_deep_tensions", 0)
                if tensions > 0:
                    st.markdown(f"**{tensions}** deep tensions")
            st.divider()
