import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from wordcloud import WordCloud
import networkx as nx
from pyvis.network import Network
import streamlit.components.v1 as components
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# ======================
# Load Dataset Function
# ======================
@st.cache_data
def load_data():
    try:
        df = pd.read_csv(r"C:\Users\lenovo\Desktop\metadata.csv\metadata.csv", 
                         low_memory=False, nrows=5000)
        df["publish_time"] = pd.to_datetime(df["publish_time"], errors="coerce")
        df["year"] = df["publish_time"].dt.year
        df["month"] = df["publish_time"].dt.to_period("M")
        df["abstract_word_count"] = df["abstract"].fillna("").apply(lambda x: len(x.split()))
        return df
    except Exception as e:
        st.error(f"❌ Failed to load dataset: {e}")
        return pd.DataFrame()

# ======================
# Streamlit Layout
# ======================
st.set_page_config(page_title="CORD-19 Data Explorer", layout="wide")
st.title("📊 CORD-19 Data Explorer")
st.write("Explore COVID-19 research metadata interactively.")

# Load data
df = load_data()
if df.empty:
    st.stop()

# ======================
# Sidebar Filters
# ======================
st.sidebar.header("🔎 Filters")
year_min, year_max = int(df["year"].min()), int(df["year"].max())
year_range = st.sidebar.slider("Select Year Range:", year_min, year_max, (year_min, year_max))

journal_options = df["journal"].dropna().unique()
selected_journals = st.sidebar.multiselect("Select Journals:", journal_options)

keyword_search = st.sidebar.text_input("Search Keyword in Title/Abstract:")

# Apply filters
filtered_df = df[(df["year"] >= year_range[0]) & (df["year"] <= year_range[1])]
if selected_journals:
    filtered_df = filtered_df[filtered_df["journal"].isin(selected_journals)]
if keyword_search:
    filtered_df = filtered_df[
        filtered_df["title"].str.contains(keyword_search, case=False, na=False) |
        filtered_df["abstract"].str.contains(keyword_search, case=False, na=False)
    ]

# ======================
# Tabs
# ======================
tab1, tab2, tab3, tab4, tab5 = st.tabs(["Overview", "Trends", "Journals", "Text Analysis", "Advanced Analysis"])

# ----------------------
# Tab 1: Overview
# ----------------------
with tab1:
    st.subheader("📌 Key Metrics")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Papers", len(filtered_df))
    col2.metric("Average Abstract Words", int(filtered_df["abstract_word_count"].mean()))
    top_author = filtered_df["authors"].mode()[0] if "authors" in filtered_df.columns else "N/A"
    col3.metric("Most Frequent Author", top_author)

    if st.checkbox("Show Raw Data Sample"):
        st.write(filtered_df.head(20))
    
    st.download_button(
        label="📥 Download Filtered Data",
        data=filtered_df.to_csv(index=False),
        file_name="filtered_covid_data.csv",
        mime="text/csv"
    )

# ----------------------
# Tab 2: Trends
# ----------------------
with tab2:
    st.subheader("📈 Papers Published Over Time")
    papers_by_year = filtered_df["year"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.barplot(x=papers_by_year.index, y=papers_by_year.values, ax=ax, color="skyblue")
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of Papers")
    ax.set_title("Papers Published by Year")
    st.pyplot(fig)

    st.subheader("📉 Monthly Trend")
    papers_by_month = filtered_df.groupby("month").size()
    st.line_chart(papers_by_month)

# ----------------------
# Tab 3: Journals
# ----------------------
with tab3:
    st.subheader("🏛 Top 10 Journals")
    top_journals = filtered_df["journal"].value_counts().head(10)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(y=top_journals.index, x=top_journals.values, ax=ax, palette="viridis")
    ax.set_xlabel("Number of Papers")
    ax.set_ylabel("Journal")
    st.pyplot(fig)

# ----------------------
# Tab 4: Text Analysis
# ----------------------
with tab4:
    st.subheader("📝 Word Cloud of Titles")
    all_words = " ".join(filtered_df["title"].dropna().astype(str)).lower().split()
    if all_words:
        wordcloud = WordCloud(width=800, height=400, background_color="white").generate(" ".join(all_words))
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wordcloud, interpolation="bilinear")
        ax.axis("off")
        st.pyplot(fig)
    else:
        st.info("No titles available for word cloud.")

    st.subheader("🔤 Most Common Words in Abstracts")
    abstract_words = " ".join(filtered_df["abstract"].dropna().astype(str)).lower().split()
    common_words = Counter(abstract_words).most_common(20)
    st.table(pd.DataFrame(common_words, columns=["Word", "Count"]))

# ----------------------
# Tab 5: Advanced Analysis
# ----------------------
with tab5:
    st.subheader("🕸 Interactive Author Collaboration Network")
    if "authors" in filtered_df.columns:
        # Create graph
        G = nx.Graph()
        for authors in filtered_df["authors"].dropna():
            authors_list = [a.strip() for a in authors.split(",")]
            for i in range(len(authors_list)):
                for j in range(i + 1, len(authors_list)):
                    G.add_edge(authors_list[i], authors_list[j])
        
        st.write("Total nodes:", len(G.nodes()), "Total edges:", len(G.edges()))
        
        # PyVis network
        net = Network(height="700px", width="100%", notebook=False)
        net.from_nx(G)
        net.repulsion(node_distance=100, central_gravity=0.3,
                      spring_length=200, spring_strength=0.05,
                      damping=0.09)
        
        # Save and render in Streamlit
        net.save_graph("author_network.html")
        HtmlFile = open("author_network.html", 'r', encoding='utf-8')
        components.html(HtmlFile.read(), height=700)
        
    else:
        st.info("No author data available.")

    st.subheader("🧩 Topic Modeling on Abstracts")
    abstracts = filtered_df["abstract"].dropna().astype(str).tolist()
    if abstracts:
        vectorizer = CountVectorizer(max_df=0.95, min_df=2, stop_words="english")
        X = vectorizer.fit_transform(abstracts)
        lda = LatentDirichletAllocation(n_components=5, random_state=42)
        lda.fit(X)
        st.write("Top words per topic:")
        for idx, topic in enumerate(lda.components_):
            top_words = [vectorizer.get_feature_names_out()[i] for i in topic.argsort()[-10:][::-1]]
            st.write(f"Topic {idx+1}: {', '.join(top_words)}")
    else:
        st.info("No abstracts available for topic modeling.")
