
import streamlit as st
import pandas as pd
import networkx as nx
import os
import re
from google import genai

st.set_page_config(
    page_title="ConstructIQ",
    page_icon="🏗️",
    layout="wide"
)

# Load data
data = pd.read_csv("activities.csv")
edges = pd.read_csv("dependencies.csv")

G = nx.DiGraph()

for _, row in data.iterrows():
    G.add_node(
        int(row["SLNO"]),
        name=row["TASK_NAME"],
        risk=row["RISK_CATEGORY"],
        total_float=row["TOTAL_FLOAT"]
    )

for _, row in edges.iterrows():
    G.add_edge(
        int(row["Source"]),
        int(row["Target"]),
        relationship=row["Relationship"],
        lag=row["Lag"]
    )

# Gemini connection
api_key = os.getenv("GEMINI_API_KEY")

try:
    api_key = st.secrets.get("GEMINI_API_KEY", api_key)
except Exception:
    pass

if api_key:
    client = genai.Client(api_key=api_key)
else:
    client = None

# Project metrics
total = len(data)
critical = (data["RISK_CATEGORY"] == "Critical").sum()
negative = (data["RISK_CATEGORY"] == "Negative Float").sum()
near_critical = (data["RISK_CATEGORY"] == "Near Critical").sum()

st.title("🏗️ ConstructIQ")
st.subheader("AI-Powered Construction Intelligence Assistant")

st.write(
    "Explore construction activities, understand schedule risks, "
    "and analyse dependencies using an interactive knowledge graph."
)

st.sidebar.title("Project Information")
st.sidebar.write("Project ID: LE23M660")
st.sidebar.write("Project: Construction Schedule Analysis")

# Dashboard
st.header("Project Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Activities", total)
c2.metric("Dependencies", G.number_of_edges())
c3.metric("Critical Activities", critical)
c4.metric("Negative Float", negative)

# Risk chart
st.header("Schedule Risk Overview")

st.bar_chart(data["RISK_CATEGORY"].value_counts())

# Activity explorer
st.header("Activity Explorer")

search = st.text_input("Search activity by name")

if search:
    results = data[
        data["TASK_NAME"].astype(str).str.contains(
            search, case=False, na=False
        )
    ]
    st.dataframe(results, use_container_width=True)

# Knowledge graph
st.header("Knowledge Graph")

st.write("Total Nodes:", G.number_of_nodes())
st.write("Total Edges:", G.number_of_edges())

# Activity retrieval
def get_activity_details(search_value):

    search_value = str(search_value).strip()

    if search_value.isdigit() and int(search_value) in G.nodes:
        node_id = int(search_value)
        row = data[data["SLNO"] == node_id].iloc[0]

    else:
        matches = data[
            data["TASK_NAME"].astype(str).str.contains(
                search_value, case=False, na=False
            )
        ]

        if matches.empty:
            return "No matching activity found."

        row = matches.iloc[0]
        node_id = int(row["SLNO"])

    predecessors = list(G.predecessors(node_id))
    successors = list(G.successors(node_id))

    predecessor_details = [
        {
            "Activity": G.nodes[p]["name"],
            "Relationship": G.edges[p, node_id].get("relationship", "Unknown"),
            "Lag": G.edges[p, node_id].get("lag", 0)
        }
        for p in predecessors
    ]

    successor_details = [
        {
            "Activity": G.nodes[s]["name"],
            "Relationship": G.edges[node_id, s].get("relationship", "Unknown"),
            "Lag": G.edges[node_id, s].get("lag", 0)
        }
        for s in successors
    ]

    return f"""
    SLNO: {node_id}
    Task Code: {row.get('TASK_CODE', 'Not available')}
    Task Name: {row['TASK_NAME']}
    Duration: {row['DURATION']}
    Start Date: {row['START_DATE']}
    Finish Date: {row['FINISH_DATE']}
    Total Float: {row['TOTAL_FLOAT']}
    Risk Category: {row['RISK_CATEGORY']}
    Predecessors with dependency details: {predecessor_details}
    Successors with dependency details: {successor_details}
    """
def get_all_downstream_activities(search_value):

    details = get_activity_details(search_value)

    if details == "No matching activity found.":
        return details

    search_value = str(search_value).strip()

    if search_value.isdigit():
        node_id = int(search_value)
    else:
        matches = data[
            data["TASK_NAME"].astype(str).str.contains(
                search_value, case=False, na=False
            )
        ]

        if matches.empty:
            return "No matching activity found."

        node_id = int(matches.iloc[0]["SLNO"])

    downstream = nx.descendants(G, node_id)

    result = []

    for node in sorted(downstream):
        row = data[data["SLNO"] == node].iloc[0]

        result.append(
            f"{row['TASK_NAME']} (SLNO: {node})"
        )

    return "\n".join(result)

# AI Chatbot
st.divider()

st.header("🤖 ConstructIQ AI Assistant")

st.write(
    "Ask questions about construction activities, "
    "dependencies, schedule risks and project information."
)

if client is None:
    st.error("Gemini API key is not configured.")

else:

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask ConstructIQ about your construction project..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

               # Activity identification
                activity_info = "No specific activity identified."

        question_lower = question.lower()

        if "downstream" in question_lower:
            match = re.search(
                r"(?:of|for)\s+(.+?)(?:\?|$)",
                question_lower
            )

            if match:
                activity_info = get_all_downstream_activities(
                    match.group(1).strip()
                )

        else:
            task_names = data["TASK_NAME"].dropna().astype(str).tolist()
            task_names = sorted(task_names, key=len, reverse=True)

            for task_name in task_names:
                if task_name.lower() in question_lower:
                    activity_info = get_activity_details(task_name)
                    break

            if activity_info == "No specific activity identified.":
                match = re.search(
                    r"\b(?:activity|slno)\s+(\d+)\b",
                    question_lower
                )

                if match:
                    activity_info = get_activity_details(match.group(1))
        near_critical_activities = data[
            data["RISK_CATEGORY"] == "Near Critical"
        ]["TASK_NAME"].tolist()

        critical_activities = data[
            data["RISK_CATEGORY"] == "Critical"
        ]["TASK_NAME"].tolist()
                near_critical_activities = data[
            data["RISK_CATEGORY"] == "Near Critical"
        ]["TASK_NAME"].tolist()

        critical_activities = data[
            data["RISK_CATEGORY"] == "Critical"
        ]["TASK_NAME"].tolist()

        duration_data = data.copy()
        duration_data["DURATION"] = pd.to_numeric(
            duration_data["DURATION"], errors="coerce"
        )

        valid_durations = duration_data.dropna(subset=["DURATION"])

        longest_activity = valid_durations.loc[
            valid_durations["DURATION"].idxmax()
        ]

        shortest_activity = valid_durations.loc[
            valid_durations["DURATION"].idxmin()
        ]

        duration_data = data.copy()
        duration_data["DURATION"] = pd.to_numeric(
            duration_data["DURATION"], errors="coerce"
        )

        valid_durations = duration_data.dropna(subset=["DURATION"])

        longest_activity = valid_durations.loc[
            valid_durations["DURATION"].idxmax()
        ]

        shortest_activity = valid_durations.loc[
            valid_durations["DURATION"].idxmin()
        ]

        project_context = f"""
        You are ConstructIQ, an AI-powered construction assistant.

        Project ID: LE23M660
        Total activities: {total}
        Total dependencies: {G.number_of_edges()}
        Critical activities: {critical}
        Near-critical activities: {near_critical}
        Near-critical activity names: {near_critical_activities}
Critical activity names: {critical_activities}
        Longest duration activity: {longest_activity['TASK_NAME']} - {longest_activity['DURATION']} days
        Shortest duration activity: {shortest_activity['TASK_NAME']} - {shortest_activity['DURATION']} days
        Near-critical activity names: {near_critical_activities}
        Critical activity names: {critical_activities}
        Negative-float activities: {negative}
        Non-critical activities:
        {(data["RISK_CATEGORY"] == "Non-Critical").sum()}

        Activity information retrieved from the knowledge graph:
        {activity_info}

        Answer using the supplied project information.
        Do not invent project facts.
        If information is unavailable, say so.

        Important:
        Dependency-based downstream activities indicate potential
        exposure, not confirmed delays or a recalculated completion date.
        """

        with st.chat_message("assistant"):

            with st.spinner("ConstructIQ is analysing your question..."):

                try:
                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=project_context + "\nQuestion: " + question
                    )

                    answer = response.text

                    st.markdown(answer)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as e:
                    st.error(f"Error: {e}")
