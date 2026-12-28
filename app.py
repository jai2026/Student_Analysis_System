import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import altair as alt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import dendrogram, linkage

from analytics.single_student import single_student_page
st.set_page_config(page_title="Student Analysis System", layout="wide")
if "dataset_view" not in st.session_state:
    st.session_state.dataset_view = "report"

st.title("📊Student Learning Behaviour Analysis")
st.markdown("### Select Analysis Mode")

col1, col2 = st.columns(2)

with col1:
    dataset_btn = st.button("📊 Dataset Analysis", use_container_width=True)

with col2:
    student_btn = st.button("🎓 Single Student Analysis", use_container_width=True)

if "page" not in st.session_state:
    st.session_state.page = "Dataset Analysis"

if dataset_btn:
    st.session_state.page = "Dataset Analysis"

if student_btn:
    st.session_state.page = "Single Student Analysis"

page = st.session_state.page

if page == "Dataset Analysis":
    st.markdown("""
    <div style="
    background: linear-gradient(90deg,#1e293b,#0f172a);
    padding:20px;
    border-radius:12px;
    border:1px solid #1f2937;
    margin-top:10px;
    margin-bottom:20px;
    ">
    <h3 style="color:white;">📂 Upload Student Dataset</h3>
    <p style="color:#94a3b8;font-size:14px;">
    Upload a CSV or Excel dataset to analyze student learning behaviour using clustering algorithms.
    </p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "",
        type=["csv", "xlsx", "xls"]
    )

    if uploaded_file is not None:

        if st.session_state.dataset_view == "report":

            # -----------------------------
            # LOAD DATASET
            # -----------------------------
            if uploaded_file.name.endswith("csv"):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
            
            st.session_state.dataset = df

            st.markdown("""
            <div style="
            background:#0f172a;
            padding:20px;
            border-radius:12px;
            border:1px solid #1f2937;
            margin-bottom:20px;
            ">
            <h3 style="color:white;">📄 Dataset Preview</h3>
            </div>
            """, unsafe_allow_html=True)

            st.dataframe(df.head(), use_container_width=True)

            col1, col2 = st.columns(2)

            with col1:
                st.metric("Total Rows", df.shape[0])

            with col2:
                st.metric("Total Columns", df.shape[1])

            st.divider()

            # -----------------------------
            # COLUMN DISTRIBUTION
            # -----------------------------
            st.markdown("## 📊 Column Distribution")
            column = st.selectbox("Select Column", df.columns)
            df_clean = df[column].dropna()

            if df_clean.nunique() == len(df_clean):
                st.warning("⚠️ This column contains unique values. Distribution may not be useful.")

            else:

                if df_clean.nunique() < 20:
                    # CATEGORICAL → BAR CHART
                    chart_data = df_clean.value_counts().head(15).reset_index()
                    chart_data.columns = [column, "Count"]

                    chart = alt.Chart(chart_data).mark_bar(color="#a855f7").encode(
                        x=alt.X(f"{column}:N", sort='-y', title=column),
                        y=alt.Y("Count:Q", title="Count"),
                        tooltip=[column, "Count"]
                    ).properties(
                        title=f"{column} Distribution"
                    )

                else:
                    # NUMERIC → HISTOGRAM
                    chart = alt.Chart(df_clean.to_frame()).mark_bar(color="#22c55e").encode(
                        x=alt.X(f"{column}:Q", bin=alt.Bin(maxbins=10), title=column),
                        y=alt.Y("count()", title="Count"),
                        tooltip=["count()"]
                    ).properties(
                        title=f"{column} Distribution"
                    )

                st.altair_chart(chart, use_container_width=True)
            # -----------------------------
            # FEATURE PREPARATION
            # -----------------------------
            numeric_df = df.select_dtypes(include=["int64","float64"])

            st.markdown("## Features Used For Clustering")
            st.write(numeric_df.columns.tolist())

            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(numeric_df)

            scaled_df = pd.DataFrame(
                scaled_data,
                columns=numeric_df.columns
            )

            # PCA for cluster visualization
            pca = PCA(n_components=2)
            pca_components = pca.fit_transform(scaled_df)

            pca_df = pd.DataFrame(
                pca_components,
                columns=["PC1","PC2"]
            )

            st.divider()
            results = []

            # -----------------------------
            # KMEANS
            # -----------------------------
            st.markdown("""
            <div style="
            background:linear-gradient(90deg,#0f172a,#1e293b);
            padding:18px;
            border-radius:12px;
            border:1px solid #1f2937;
            margin-top:20px;
            margin-bottom:15px;
            ">
            <h3 style="color:white;">🔵 K-Means Clustering Analysis</h3>
            <p style="color:#94a3b8;font-size:14px;">
            This algorithm groups students based on similar learning behaviours such as quiz performance, practice time, and platform engagement.
            </p>
            </div>
            """, unsafe_allow_html=True)

            # -----------------------------
            # SELECT FEATURES (IMPORTANT FIX)
            # -----------------------------
            X = df.select_dtypes(include=['number'])

            # -----------------------------
            # SCALING (ensure this exists)
            # -----------------------------
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            scaled_df = scaler.fit_transform(X)

            # -----------------------------
            # K VALUE
            # -----------------------------
            k = st.slider("Number of Clusters", 2, 6, 3)

            # -----------------------------
            # TRAIN MODEL
            # -----------------------------
            from sklearn.cluster import KMeans
            kmeans = KMeans(n_clusters=k, random_state=42)
            kmeans_labels = kmeans.fit_predict(scaled_df)

            df["KMeans_Cluster"] = kmeans_labels

            # =============================
            # SAVE EVERYTHING 
            # =============================
            import pickle

            # Save model
            with open("models/kmeans.pkl", "wb") as f:
                pickle.dump(kmeans, f)

            # Save scaler
            with open("models/scaler.pkl", "wb") as f:
                pickle.dump(scaler, f)

            # Save features
            st.session_state.model_features = list(X.columns)

            # -----------------------------
            # CREATE CLUSTER MAPPING
            # -----------------------------
            cluster_summary = {}

            for i in range(k):
                cluster_data = X[kmeans_labels == i]
                cluster_summary[i] = cluster_data.mean().mean()

            # ✅ SORT CLUSTERS (IMPORTANT)
            sorted_clusters = sorted(cluster_summary.items(), key=lambda x: x[1])
            cluster_map = {}

            n = len(sorted_clusters)
            for idx, (cluster_id, _) in enumerate(sorted_clusters):
        
                if idx == 0:
                    cluster_map[cluster_id] = "Passive Learner"

                elif idx == 1 and n >= 4:
                    cluster_map[cluster_id] = "Struggling Learner"

                elif idx == n - 1:
                    cluster_map[cluster_id] = "Advanced Learner"

                else:
                    cluster_map[cluster_id] = "Consistent Learner"

            # Save mapping
            st.session_state.cluster_map = cluster_map

            # =============================
            # METRICS
            # =============================
            from sklearn.metrics import silhouette_score, davies_bouldin_score

            silhouette_kmeans = silhouette_score(scaled_df, kmeans_labels)
            db_kmeans = davies_bouldin_score(scaled_df, kmeans_labels)

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    label="Silhouette Score",
                    value=round(silhouette_kmeans, 3),
                    help="Higher value means better cluster separation"
                )

            with col2:
                st.metric(
                    label="Davies-Bouldin Index",
                    value=round(db_kmeans, 3),
                    help="Lower value means better clustering"
                )

            results.append({
                "Algorithm": "KMeans",
                "Silhouette": silhouette_kmeans,
                "Davies-Bouldin": db_kmeans
            })
            # =============================
            # VISUALIZATION
            # =============================
            

            # -----------------------------
            # HIERARCHICAL
            # -----------------------------
            st.markdown("""
            <div style="
            background:linear-gradient(90deg,#0f172a,#1e293b);
            padding:18px;
            border-radius:12px;
            border:1px solid #1f2937;
            margin-top:20px;
            margin-bottom:15px;
            ">
            <h3 style="color:white;">🟢 Hierarchical Clustering Analysis</h3>
            <p style="color:#94a3b8;font-size:14px;">
            This algorithm builds a hierarchy of clusters by progressively merging similar student behaviour patterns, helping visualize relationships between learners.
            </p>
            </div>
            """, unsafe_allow_html=True)
            h_k = st.slider("Hierarchical Clusters", 2, 6, 3)
            st.session_state["h_k"] = h_k
            hierarchical = AgglomerativeClustering(n_clusters=h_k)
            h_labels = hierarchical.fit_predict(scaled_df)

            df["Hierarchical_Cluster"] = h_labels

            silhouette_h = silhouette_score(scaled_df, h_labels)
            db_h = davies_bouldin_score(scaled_df, h_labels)

            col1, col2 = st.columns(2)

            col1.metric("Silhouette Score", round(silhouette_h,3))
            col2.metric("Davies-Bouldin Index", round(db_h,3))
            results.append({
                "Algorithm": "Hierarchical",
                "Silhouette": silhouette_h,
                "Davies-Bouldin": db_h
            })

            
            # -----------------------------
            # DBSCAN
            # -----------------------------
            st.markdown("""
            <div style="
            background:linear-gradient(90deg,#0f172a,#1e293b);
            padding:18px;
            border-radius:12px;
            border:1px solid #1f2937;
            margin-top:20px;
            margin-bottom:15px;
            ">
            <h3 style="color:white;">🟣 DBSCAN Clustering Analysis</h3>
            <p style="color:#94a3b8;font-size:14px;">
            DBSCAN groups students based on dense regions of learning behaviour and identifies outliers, which can represent unusual or struggling learning patterns.
            </p>
            </div>
            """, unsafe_allow_html=True)

            eps = st.slider("EPS", 0.1, 5.0, 0.5)
            min_samples = st.slider("Min Samples", 2, 10, 1)

            dbscan = DBSCAN(eps=eps, min_samples=min_samples)

            db_labels = dbscan.fit_predict(scaled_df)

            df["DBSCAN_Cluster"] = db_labels

            # Remove noise points (-1)

            mask = db_labels != -1
            filtered_data = scaled_df[mask]
            filtered_labels = db_labels[mask]

            num_clusters = len(set(filtered_labels))
            num_samples = len(filtered_labels)

            # Proper validation
            if num_clusters > 1 and num_clusters < num_samples:
                silhouette_db = silhouette_score(filtered_data, filtered_labels)
                db_db = davies_bouldin_score(filtered_data, filtered_labels)
            else:
                silhouette_db = 0
                db_db = 0

            col1, col2 = st.columns(2)

            col1.metric("Silhouette Score", round(silhouette_db,3))
            col2.metric("Davies-Bouldin Index", round(db_db,3))
            results.append({
                "Algorithm": "DBSCAN",
                "Silhouette": silhouette_db,
                "Davies-Bouldin": db_db
            })


            



            st.session_state.df = df
            st.session_state.scaled_df = scaled_df
            st.session_state.pca_df = pca_df
            st.session_state.results = results
            

        # =========================================================
        # STUDENT ANALYTICS METRICS (DYNAMIC VERSION)
        # =========================================================
            if st.button("🧠 View Cluster Analysis"):
                st.session_state.dataset_view = "cluster"
                st.rerun()
            st.markdown("## 📈 Student Learning Analytics")

            # -----------------------------
            # DETECT FEATURES
            # -----------------------------
            engagement_features = []
            performance_features = []
            effort_features = []

            for col in df.columns:
                name = col.lower()

                if any(k in name for k in ["login", "session", "practice", "video", "assignment", "click", "activity", "resource"]):
                    engagement_features.append(col)

                if any(k in name for k in ["score", "marks", "accuracy", "grade"]):
                    performance_features.append(col)

                if any(k in name for k in ["time", "hours", "duration", "practice", "study"]):
                    effort_features.append(col)

            # -----------------------------
            # NORMALIZATION FUNCTION
            # -----------------------------
            def normalize(series):
                return (series - series.min()) / (series.max() - series.min() + 1e-5)

            # -----------------------------
            # ENGAGEMENT SCORE
            # -----------------------------
            if len(engagement_features) > 0:

                weights = 1 / len(engagement_features)
                score = 0

                for col in engagement_features:
                    score += normalize(df[col]) * weights

                df["Engagement_Score"] = score * 100

            # -----------------------------
            # LEARNING EFFICIENCY
            # -----------------------------
            if len(performance_features) > 0 and len(effort_features) > 0:

                performance = df[performance_features].mean(axis=1)
                effort = df[effort_features].sum(axis=1)

                efficiency = performance / (effort + 1e-5)

                df["Learning_Efficiency"] = normalize(efficiency) * 100


            # =========================================================
            # ENGAGEMENT SCORE ANALYSIS
            # =========================================================

            if "Engagement_Score" in df.columns:

                st.subheader("Engagement Score Distribution")
                st.markdown('<div class="graph-card">', unsafe_allow_html=True)

                chart = alt.Chart(df).mark_bar(color="#06cac6").encode(
                    x=alt.X("Engagement_Score:Q", bin=alt.Bin(maxbins=8)),
                    y="count()"
                ).properties(
                    title="Student Engagement Distribution"
                )

                st.altair_chart(chart, use_container_width=True)

                avg_engagement = df["Engagement_Score"].mean()
                min_engagement = df["Engagement_Score"].min()
                max_engagement = df["Engagement_Score"].max()

                st.markdown(
                f"""
                <div style="
                background-color:#1e293b;
                padding:18px;
                border-radius:12px;
                border-left:6px solid #38bdf8;
                font-size:14px;
                box-shadow:0px 4px 10px rgba(0,0,0,0.4);
                margin-top:10px;
                width:100%;
                ">

                <h4 style="color:#38bdf8;">📈 Graph Insight</h4>

                The engagement scores of students range from  
                <b>{round(min_engagement,2)}</b> to <b>{round(max_engagement,2)}</b>.

                The average engagement score is  
                <b>{round(avg_engagement,2)}</b>.

                This reflects overall student activity across available interaction features.

                Higher scores indicate more active participation.

                </div>
                """,
                unsafe_allow_html=True
                )

                st.markdown('</div>', unsafe_allow_html=True)

            else:
                st.warning("Engagement Score cannot be computed for this dataset.")


            # =========================================================
            # LEARNING EFFICIENCY ANALYSIS
            # =========================================================

            if "Learning_Efficiency" in df.columns:

                st.subheader("Learning Efficiency Distribution")
                st.markdown('<div class="graph-card">', unsafe_allow_html=True)

                chart = alt.Chart(df).mark_bar(color="#6101b6").encode(
                    x=alt.X(
                        "Learning_Efficiency:Q",
                        bin=alt.Bin(maxbins=8),
                        title="Learning Efficiency"
                    ),
                    y=alt.Y(
                        "count()",
                        title="Number of Students"
                    )
                ).properties(
                    title="Learning Efficiency Distribution"
                )

                st.altair_chart(chart, use_container_width=True)

                avg_efficiency = df["Learning_Efficiency"].mean()
                min_eff = df["Learning_Efficiency"].min()
                max_eff = df["Learning_Efficiency"].max()

                st.markdown(
                f"""
                <div style="
                background-color:#1e293b;
                padding:18px;
                border-radius:12px;
                border-left:6px solid #22c55e;
                font-size:14px;
                box-shadow:0px 4px 10px rgba(0,0,0,0.4);
                margin-top:10px;
                width:100%;
                ">

                <h4 style="color:#22c55e;">📈 Graph Insight</h4>

                Learning efficiency ranges from  
                <b>{round(min_eff,2)}</b> to <b>{round(max_eff,2)}</b>.

                The average efficiency score is  
                <b>{round(avg_efficiency,2)}</b>.

                This shows how effectively students perform relative to effort.

                Higher values indicate better learning outcomes with less effort.

                </div>
                """,
                unsafe_allow_html=True
                )

                st.markdown('</div>', unsafe_allow_html=True)

            else:
                st.warning("Learning Efficiency cannot be computed for this dataset.")

            # -----------------------------
            # PIE CHART
            # -----------------------------
            # =========================================================
            # APPLY DYNAMIC MAPPING (REQUIRED FOR CHARTS)
            # =========================================================

            df["Learner_Type"] = df["KMeans_Cluster"].map(cluster_map)

            learner_counts = df["Learner_Type"].value_counts().reset_index()
            learner_counts.columns = ["Learner Type", "Students"]

            total_students = len(df)
            
            st.markdown("## 🥧 Learner Distribution")


            chart = alt.Chart(learner_counts).mark_arc(innerRadius=40).encode(
                theta=alt.Theta(field="Students", type="quantitative"),
                color=alt.Color(
                    field="Learner Type",
                    type="nominal",
                    scale=alt.Scale(
                        domain=[
                            "Advanced Learner",
                            "Consistent Learner",
                            "Passive Learner",
                            "Struggling Learner"
                        ],
                        range=[
                            "#22c55e",
                            "#6366f1",
                            "#f59e0b",
                            "#ef4444"
                        ]
                    )
                ),
                tooltip=["Learner Type", "Students"]
            ).properties(
                
            )

            st.altair_chart(chart, use_container_width=True)

            for i, row in learner_counts.iterrows():
                learner = row["Learner Type"]
                count = row["Students"]
                percent = (count / total_students) * 100

                st.markdown(f"""
                <div style="
                background-color:#1e293b;
                padding:12px;
                border-radius:10px;
                ">
                <b style="color:#60a5fa;">{round(percent,1)}%</b> — {learner} 
                </div>
                """, unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)

            st.divider()

        # -----------------------------
        # CLUSTER PROGRESS
        # -----------------------------
            st.markdown("## Cluster Distribution Progress")
            
            for i,row in learner_counts.iterrows():

                learner_type = row["Learner Type"]
                count = row["Students"]

                progress = count/total_students

                st.write(f"{learner_type} — {count} students")

                st.progress(progress)

            st.divider()
        
        # ===============================
        # PRACTICE MODE ANALYSIS
        # ===============================
            mode_map = {
                "Video Learning": ["video", "lecture", "watch"],
                "Practice Mode": ["practice", "exercise", "problem"],
                "Quiz Mode": ["quiz", "test"],
                "Assignment Mode": ["assign", "task", "submission"]
            }

            mode_scores = {}

            for mode, keywords in mode_map.items():
                cols = [col for col in df.columns if any(k in col.lower() for k in keywords)]

                if cols:
                    mode_scores[mode] = df[cols].mean().mean()
            mode_df = pd.DataFrame(list(mode_scores.items()), columns=["Mode", "Score"])

            st.markdown("### 📊 Learning Mode Evaluation")

            st.bar_chart(mode_df.set_index("Mode"))

            best_mode = mode_df.loc[mode_df["Score"].idxmax(), "Mode"]

            st.markdown(f"""
            <div style="
            background:#1e293b;
            padding:15px;
            border-radius:50px;
            margin-top:10px;
            ">
            Students are preferring <b>{best_mode}</b> for learning.
            </div>
            """, unsafe_allow_html=True)



            # -----------------------------
            # LEARNER INSIGHTS
            # -----------------------------

            st.markdown("## 🧠 Learner Insights")

            cols = st.columns(3)

            # class averages
            class_quiz = df["QuizScore"].mean() if "QuizScore" in df.columns else 0
            class_practice = df["PracticeTime"].mean() if "PracticeTime" in df.columns else 0
            class_video = df["VideoTime"].mean() if "VideoTime" in df.columns else 0
            class_login = df["LoginFrequency"].mean() if "LoginFrequency" in df.columns else 0

            for i,row in learner_counts.iterrows():

                learner_type=row["Learner Type"]
                count=row["Students"]

                students=df[df["Learner_Type"]==learner_type]

                avg_quiz = students["QuizScore"].mean() if "QuizScore" in df.columns else 0
                avg_practice = students["PracticeTime"].mean() if "PracticeTime" in df.columns else 0
                avg_video = students["VideoTime"].mean() if "VideoTime" in df.columns else 0
                avg_login = students["LoginFrequency"].mean() if "LoginFrequency" in df.columns else 0

                rec=[]

                # Compare with class behaviour
                if avg_quiz > class_quiz:
                    rec.append("Students demonstrate strong conceptual understanding.")

                else:
                    rec.append("Students should focus more on strengthening core concepts.")

                if avg_practice > class_practice:
                    rec.append("Practice engagement is strong. Encourage challenging problem sets.")

                else:
                    rec.append("Increase daily practice to improve problem solving ability.")

                if avg_video > avg_practice:
                    rec.append("Students rely heavily on passive learning. Add more interactive exercises.")

                if avg_login < class_login:
                    rec.append("Encourage consistent platform engagement and learning routine.")

                if avg_quiz > 85:
                    rec.append("Introduce advanced projects, competitions, and research tasks.")

                if avg_practice > 120:
                    rec.append("Students are ready for complex problem-solving challenges.")

                rec_text="<br>".join([f"• {r}" for r in rec])

                with cols[i%3]:

                    st.markdown(f"### {learner_type}")
                    st.write(f"{count} Students Detected")

                    if learner_type=="Advanced Learner":

                        st.markdown(f"""
                        <div style="background:#134e4a;padding:15px;border-radius:10px;color:#86efac">
                        {rec_text}
                        </div>
                        """,unsafe_allow_html=True)

                    elif learner_type=="Consistent Learner":

                        st.markdown(f"""
                        <div style="background:#1e3a5f;padding:15px;border-radius:10px;color:#60a5fa">
                        {rec_text}
                        </div>
                        """,unsafe_allow_html=True)

                    elif learner_type=="Passive Learner":

                        st.markdown(f"""
                        <div style="background:#4d4d0f;padding:15px;border-radius:10px;color:#fde047">
                        {rec_text}
                        </div>
                        """,unsafe_allow_html=True)

                    elif learner_type=="Struggling Learner":

                        st.markdown(f"""
                        <div style="background:#4c0519;padding:15px;border-radius:10px;color:#fca5a5">
                        {rec_text}
                        </div>
                        """,unsafe_allow_html=True)

                    if st.button(f"View {learner_type} Students",key=i):

                        st.dataframe(students)

            # -----------------------------
            # OVERALL CLASS INSIGHT
            # -----------------------------

            st.markdown("## 🚀 Overall Class Insight")

            avg_quiz = df["QuizScore"].mean() if "QuizScore" in df.columns else 0
            avg_practice = df["PracticeTime"].mean() if "PracticeTime" in df.columns else 0
            avg_video = df["VideoTime"].mean() if "VideoTime" in df.columns else 0
            avg_login = df["LoginFrequency"].mean() if "LoginFrequency" in df.columns else 0

            characteristics=[]
            recommendations=[]

            # Behaviour analysis

            if avg_quiz > 80:
                characteristics.append("Students show strong academic performance.")
                recommendations.append("Introduce advanced topics and project-based learning.")

            elif avg_quiz < 60:
                characteristics.append("Overall quiz scores indicate conceptual gaps.")
                recommendations.append("Provide concept revision sessions and guided learning.")

            if avg_practice > avg_video:
                characteristics.append("Students prefer hands-on learning.")
                recommendations.append("Introduce complex practice problems and coding tasks.")

            else:
                characteristics.append("Students rely more on video learning.")
                recommendations.append("Add more interactive assignments and quizzes.")

            if avg_login > 6:
                characteristics.append("Students show high engagement with the learning platform.")
                recommendations.append("Introduce collaborative projects and peer learning.")

            else:
                characteristics.append("Learning engagement is moderate.")
                recommendations.append("Encourage regular study schedules and activity tracking.")

            # fallback
            if len(characteristics)==0:
                characteristics.append("Learning behaviour appears balanced across the class.")
                recommendations.append("Maintain current teaching strategy with moderate challenges.")

            char_text="<br>".join([f"✔ {c}" for c in characteristics])
            rec_text="<br>".join([f"• {r}" for r in recommendations])

            with st.expander("View Class Insight"):

                st.markdown(f"""

                <div style="background:#1f2937;padding:30px;border-radius:15px">

                <h3 style="color:#38bdf8;">Characteristics</h3>

                {char_text}

                <h3 style="color:#4ade80;">Recommendation</h3>

                {rec_text}

                </div>

                """, unsafe_allow_html=True)
        
        elif st.session_state.dataset_view == "cluster":

            st.markdown("## 🧠 Cluster Analysis")

            df = st.session_state.df
            scaled_df = st.session_state.scaled_df
            pca_df = st.session_state.pca_df
            results = pd.DataFrame(st.session_state.results)

            # =====================
            # KMEANS
            # =====================
            

            # combine PCA + cluster into one dataframe
            if len(df) > 500:
                sample_idx = df.sample(n=500, random_state=42).index
                plot_df = pca_df.loc[sample_idx].copy()
                plot_df["Cluster"] = df.loc[sample_idx, "KMeans_Cluster"].astype(str)
            else:
                plot_df = pca_df.copy()
                plot_df["Cluster"] = df["KMeans_Cluster"].astype(str)

            chart = alt.Chart(plot_df).mark_circle(size=200).encode(
                x=alt.X("PC1:Q", title="Principal Component 1"),
                y=alt.Y("PC2:Q", title="Principal Component 2"),
                color=alt.Color(
                    "Cluster:N",
                    scale=alt.Scale(scheme="set1"),
                    legend=alt.Legend(title="Cluster")
                ),
                tooltip=["Cluster", "PC1", "PC2"],
                opacity=alt.value(0.7)
            ).properties(
                title="K-Means Cluster Visualization"
            )

            st.altair_chart(chart, use_container_width=True)
            st.divider()
            # =====================
            # HIERARCHICAL
            # =====================
            

            # -------- Hierarchical Scatter --------
            if len(df) > 500:
                sample_idx = df.sample(n=500, random_state=42).index
                plot_df = pca_df.loc[sample_idx].copy()
                plot_df["Cluster"] = df.loc[sample_idx, "Hierarchical_Cluster"].astype(str)
            else:
                plot_df = pca_df.copy()
                plot_df["Cluster"] = df["Hierarchical_Cluster"].astype(str)

            chart = alt.Chart(plot_df).mark_circle(size=200, opacity=0.7).encode(
                x=alt.X("PC1:Q", title="Principal Component 1"),
                y=alt.Y("PC2:Q", title="Principal Component 2"),
                color=alt.Color(
                    "Cluster:N",
                    scale=alt.Scale(scheme="set2"),
                    legend=alt.Legend(title="Cluster")
                ),
                tooltip=["Cluster", "PC1", "PC2"]
            ).properties(
                title="Hierarchical Cluster Visualization"
            )

            st.altair_chart(chart, use_container_width=True)


            # -------- Dendrogram --------
            st.subheader("Hierarchical Dendrogram")

            sample_scaled = scaled_df[:50]
            linked = linkage(sample_scaled, method="ward")

            fig, ax = plt.subplots(figsize=(8, 3))

            h_k = st.session_state.get("h_k", 3)

            if h_k < len(sample_scaled):
                threshold = linked[len(sample_scaled) - h_k, 2]
            else:
                threshold = None

            dendrogram(
                linked,
                ax=ax,
                leaf_rotation=30,
                leaf_font_size=8,
                color_threshold=threshold
            )

            ax.set_title("Hierarchical Clustering Dendrogram", fontsize=11)
            ax.set_xlabel("Students", fontsize=10)
            ax.set_ylabel("Cluster Distance", fontsize=10)

            ax.grid(True, linestyle="--", alpha=0.3)

            st.pyplot(fig, use_container_width=True)

            st.divider()

            # =====================
            # DBSCAN
            # =====================
            # prepare data
            if len(df) > 500:
                sample_idx = df.sample(n=500, random_state=42).index
                plot_df = pca_df.loc[sample_idx].copy()
                plot_df["Cluster"] = df.loc[sample_idx, "DBSCAN_Cluster"].astype(str)
            else:
                plot_df = pca_df.copy()
                plot_df["Cluster"] = df["DBSCAN_Cluster"].astype(str)

            # Handle noise
            plot_df["Cluster"] = plot_df["Cluster"].replace("-1", "Noise")

            chart = alt.Chart(plot_df).mark_circle(size=200, opacity=0.7).encode(
                x=alt.X("PC1:Q", title="Principal Component 1"),
                y=alt.Y("PC2:Q", title="Principal Component 2"),
                color=alt.Color(
                    "Cluster:N",
                    scale=alt.Scale(scheme="set3"),
                    legend=alt.Legend(title="Cluster")
                ),
                tooltip=["Cluster", "PC1", "PC2"]
            ).properties(
                title="DBSCAN Cluster Visualization"
            )

            st.altair_chart(chart, use_container_width=True)
            st.divider()
            # =====================
            # COMPARISON
            # =====================
            # -----------------------------
            # ALGORITHM COMPARISON
            # -----------------------------
            # Remove DBSCAN if invalid
            results = pd.DataFrame(results)
            table_results = results[
                ~((results["Algorithm"] == "DBSCAN") & (results["Silhouette"] == 0))
            ]

            st.markdown("## 🧠Clustering Algorithm Comparison")
            st.dataframe(table_results, use_container_width=True)
            valid_algos = results[results["Silhouette"] > 0]

            best_algo = valid_algos.sort_values("Silhouette", ascending=False).iloc[0]

            st.markdown(f"""
            <div style="
            background:linear-gradient(90deg,#14532d,#166534);
            padding:18px;
            border-radius:12px;
            border-left:6px solid #22c55e;
            margin-top:10px;
            ">
            <b style="color:white;">🏆 Best Clustering Algorithm: {best_algo['Algorithm']}</b><br>
            <span style="color:#bbf7d0;">Silhouette Score: {round(best_algo['Silhouette'],3)}</span>
            </div>
            """, unsafe_allow_html=True)

            if (results[results["Algorithm"]=="DBSCAN"]["Silhouette"] == 0).any():
                st.markdown("""
                <div style="
                background-color:#1e293b;
                padding:12px;
                border-radius:8px;
                margin-top:10px;
                font-size:14px;
                color:#cbd5f5;
                ">
                DBSCAN could not form meaningful clusters for this dataset. It works better for density-based or spatial data.
                </div>
                """, unsafe_allow_html=True)
            st.divider()
            if st.button("⬅ Back to Report"):
                st.session_state.dataset_view = "report"
                st.rerun()

elif page == "Single Student Analysis":

    single_student_page()