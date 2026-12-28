import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import numpy as np
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from io import BytesIO

def generate_pdf(learner_type, input_df, insights, recs):
    buffer = BytesIO()

    doc = SimpleDocTemplate(buffer)
    styles = getSampleStyleSheet()

    elements = []

    elements.append(Paragraph("Student Learning Report", styles['Title']))
    elements.append(Spacer(1, 10))

    elements.append(Paragraph(f"Learner Type: {learner_type}", styles['Heading2']))
    elements.append(Spacer(1, 10))

    elements.append(Paragraph("Input Summary:", styles['Heading3']))
    for col in input_df.columns:
        val = input_df[col][0]
        elements.append(Paragraph(f"{col}: {val}", styles['Normal']))
    elements.append(Spacer(1, 10))

    elements.append(Paragraph("Insights:", styles['Heading3']))
    for i in insights:
        elements.append(Paragraph(f"- {i}", styles['Normal']))
    elements.append(Spacer(1, 10))

    elements.append(Paragraph("Recommendations:", styles['Heading3']))
    for r in recs:
        elements.append(Paragraph(f"- {r}", styles['Normal']))

    doc.build(elements)

    buffer.seek(0)
    return buffer

def single_student_page():

    # -----------------------------
    # CHECK REQUIRED DATA
    # -----------------------------
    if "dataset" not in st.session_state:
        st.warning("⚠️ Please go to 'Dataset Analysis' and upload data first.")
        if st.button("Go to Dataset Analysis"):
            st.session_state.page = "Dataset Analysis"
        return

    if "cluster_map" not in st.session_state:
        st.warning("Please run dataset analysis first.")
        st.stop()

    if "model_features" not in st.session_state:
        st.warning("Model features not found. Run dataset analysis.")
        st.stop()

    df = st.session_state.dataset
    cluster_map = st.session_state.cluster_map
    model_features = st.session_state.model_features

    # -----------------------------
    # LOAD MODEL + SCALER
    # -----------------------------
    try:
        with open("models/kmeans.pkl", "rb") as f:
            model = pickle.load(f)

        with open("models/scaler.pkl", "rb") as f:
            scaler = pickle.load(f)

    except:
        st.error("Model not found. Run dataset analysis.")
        st.stop()

    st.title("🎓 Single Student Learning Analysis")

    # -----------------------------
    # INPUT UI (BASED ON MODEL FEATURES)
    # -----------------------------
    st.markdown("""
    <style>
    .block-container {
        padding-top: 1rem;
    }
    </style>
    """, unsafe_allow_html=True)

    with st.expander("Enter Student Data", expanded=True):
        user_input = {}

        for col in model_features:
            val = st.number_input(f"{col}", min_value=0.0)
            user_input[col] = val
        

    # -----------------------------
    # ANALYZE BUTTON
    # -----------------------------
    if st.button("Analyze Student"):
        if all(value == 0 for value in user_input.values()):
            st.error("Please enter meaningful values. All inputs cannot be zero.")
            st.stop()

        # -----------------------------
        # CREATE INPUT DATAFRAME
        # -----------------------------
        input_df = pd.DataFrame([user_input])

        # Ensure correct order
        input_df = input_df[model_features]

        # -----------------------------
        # SCALE INPUT
        # -----------------------------
        scaled_input = scaler.transform(input_df)

        # -----------------------------
        # PREDICT CLUSTER
        # -----------------------------
        cluster = model.predict(scaled_input)[0]

        # -----------------------------
        # MAP TO LABEL
        # -----------------------------
        learner_type = cluster_map.get(cluster, "Unknown")

        # -----------------------------
        # BASIC METRICS (OPTIONAL)
        # -----------------------------
        st.markdown(
            "<h2 style='color:#a78bfa; font-weight:600;'>Input Summary</h2>",
            unsafe_allow_html=True
        )
        st.dataframe(input_df)
        st.divider()


        # -----------------------------
        # DISPLAY RESULT
        # -----------------------------

        # -----------------------------
        # PREMIUM LEARNER CARD (SAFE VERSION)
        # -----------------------------

        # Mapping
        if learner_type == "Advanced Learner":
            bg = "#1e3a8a"
            color = "#3b82f6"

        elif learner_type == "Consistent Learner":
            bg = "#14532d"
            color = "#22c55e"

        elif learner_type == "Struggling Learner":
            bg = "#7c2d12"
            color = "#f97316"

        elif learner_type == "Passive Learner":
            bg = "#7f1d1d"
            color = "#ef4444"

        # Title
        st.markdown(
            "<h2 style='color:#22d3ee; font-weight:600;'>Learner Profile</h2>",
            unsafe_allow_html=True
        )

     
    

        
        st.markdown(f"""
        <div style="
        background:{bg};
        padding:20px;
        border-radius:15px;
        border-left:6px solid {color};
        color:white;
        font-size:22px;
        font-weight:600;
        ">
        {learner_type}
        </div>
        """, unsafe_allow_html=True)

        st.divider()
        # -----------------------------
        # STUDENT VS CLUSTER COMPARISON
        # -----------------------------

        st.markdown(
            "<h2 style='color:#e5e7eb; font-weight:600;'>Student vs Cluster Comparison</h2>",
            unsafe_allow_html=True
        )

        if "dataset" in st.session_state:

            df = st.session_state.dataset
            cluster_data = df[df["KMeans_Cluster"] == cluster]

            numeric_cols = input_df.select_dtypes(include=['number']).columns
            cols = list(numeric_cols)[:5]

            student_values = input_df[cols].iloc[0]
            cluster_avg = cluster_data[cols].mean()

            # Create DataFrame for chart
            chart_df = pd.DataFrame({
                "Student": student_values,
                "Cluster Avg": cluster_avg
            })

            st.bar_chart(chart_df)
        st.divider()

        

        insights = []

        if learner_type == "Advanced Learner":
            insights = [
                "Strong performance and high engagement.",
                "Demonstrates excellent conceptual understanding."
            ]

        elif learner_type == "Consistent Learner":
            insights = [
                "Stable learning behavior with moderate performance.",
                "Shows consistent effort but needs improvement."
            ]

        elif learner_type == "Passive Learner":
            insights = [
                "Low engagement and passive learning behavior.",
                "Relies more on content consumption than practice."
            ]

        elif learner_type == "Struggling Learner":
            insights = [
                "Student is struggling with understanding concepts.",
                "Difficulty in applying learned knowledge."
            ]

        insights.append("Consistency in learning patterns can improve outcomes.")

        # Convert to HTML
        insights_html = "".join([f"<li>👉 {point}</li>" for point in insights])

        st.markdown(f"""
        <div style="
        background:#1e3a8a20;
        padding:20px;
        border-radius:16px;
        border:1px solid #3b82f6;
        margin-bottom:25px;
        ">

        <h3 style="color:#60a5fa;">💡 Insights</h3>

        <ul style="color:white; font-size:15px; padding-left:0px; list-style:none;">
        {insights_html}
        </ul>

        </div>
        """, unsafe_allow_html=True)

        recs = []

        if learner_type == "Advanced Learner":
            recs = [
                "Try advanced challenges and competitions.",
                "Engage in research-oriented learning."
            ]

        elif learner_type == "Consistent Learner":
            recs = [
                "Increase practice and strengthen concepts.",
                "Focus on improving problem-solving speed."
            ]

        elif learner_type == "Passive Learner":
            recs = [
                "Improve engagement and reduce passive learning.",
                "Start solving problems actively."
            ]

        elif learner_type == "Struggling Learner":
            recs = [
                "Focus on basics and guided learning.",
                "Practice step-by-step problem solving."
            ]

        recs.append("Maintain a consistent study schedule.")

        # Convert to HTML
        recs_html = "".join([f"<li>👉 {point}</li>" for point in recs])

        st.markdown(f"""
        <div style="
        background:#92400e20;
        padding:20px;
        border-radius:16px;
        border:1px solid #f59e0b;
        margin-bottom:25px;
        ">

        <h3 style="color:#facc15;">🎯 Recommendations</h3>

        <ul style="color:white; font-size:15px; padding-left:0px; list-style:none;">
        {recs_html}
        </ul>

        </div>
        """, unsafe_allow_html=True)
    
        # -----------------------------
        # DOWNLOAD PDF
        # -----------------------------
        pdf = generate_pdf(learner_type, input_df, insights, recs)

        st.download_button(
            label="📄 Download Report",
            data=pdf,
            file_name="student_report.pdf",
            mime="application/pdf"
        )

        