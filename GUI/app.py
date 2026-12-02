import logging
import os
import sys
from collections import defaultdict
from pathlib import Path

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx


if __name__ == "__main__" and get_script_run_ctx(suppress_warning=True) is None:
    print("Opening GUI at http://localhost:8501", flush=True)
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(Path(__file__).resolve()),
            "--server.headless=false",
            "--server.port=8501",
        ],
    )


#Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
BUILD_FOLDER = PROJECT_ROOT / "build"


#Statistics Graphs generated from the dataset
GRAPH_FILES = [
    ("top_categories.png", "Most Common Categories (Excl. Unknown)"),
    ("category_transitions.png", "Category Transition Probabilities"),
    ("category_transition_lift.png", "Category Transition Lift (True Affinity)"),
    ("repeat_vs_switch.png", "Repeat vs. Switch Behavior"),
    ("temporal_trend.png", "Activity Over Time"),
    ("user_activity_distribution.png", "User Activity Distribution"),
]


# Fixed interface settings
TOP_K = 5
TREE_LEVELS = 1


 #Amazon-theme colors and layout
def set_page_style():
   
    st.set_page_config(
        page_title="Amazon Product Relevance",
        page_icon="🛒",
        layout="wide",
    )

    st.markdown(
        """
        <style>
        .block-container {
            max-width: 1200px;
            padding-top: 2rem;
        }

        .amazon-header {
            background-color: #232f3e;
            color: white;
            padding: 20px 25px;
            border-bottom: 5px solid #ff9900;
            border-radius: 6px;
            margin-bottom: 20px;
        }

        .amazon-header span {
            color: #ff9900;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def load_recommender():
    #Load the model only once.
    from recommender import Recommender

    return Recommender()


#Tree 
def get_tree_positions(nodes):
    
    children = defaultdict(list)
    depths = {}

    for node in nodes:
        node_id = node["id"]
        depths[node_id] = node["depth"]

        if node["parent"] is not None:
            children[node["parent"]].append(node_id)

    positions = {}
    next_row = [0]

    def place_node(node_id):
        child_nodes = children[node_id]

        if child_nodes:
            child_rows = [
                place_node(child_id)
                for child_id in child_nodes
            ]

            row = sum(child_rows) / len(child_rows)
        else:
            row = next_row[0]
            next_row[0] += 1

        positions[node_id] = (
            depths[node_id],
            -row,
        )

        return row

    place_node("root")

    return positions


def create_tree_figure(nodes, edges):
    import plotly.graph_objects as go

    positions = get_tree_positions(nodes)
    figure = go.Figure()

    # Draw lines between parent and child categories.
    for edge in edges:
        start = positions[edge["source"]]
        end = positions[edge["target"]]

        figure.add_trace(
            go.Scatter(
                x=[start[0],end[0]],
                y=[start[1],end[1]],
                mode="lines",
                line={
                    "color": "#b7c0c8",
                    "width": 2,
                },
                hoverinfo="none",
                showlegend=False,
            )
        )

    # Draw the category circles and labels.
    depths = sorted(
        {node["depth"] for node in nodes}
    )

    for depth in depths:
        current_nodes =[
            node
            for node in nodes
            if node["depth"] == depth
        ]

        labels =[]

        for node in current_nodes:
            if depth ==0:
                labels.append(node["label"])
            else:
                labels.append(
                    f"{node['label']}<br>"
                    f"{node['probability']:.1%}"
                )

        figure.add_trace(
            go.Scatter(
                x=[
                    positions[node["id"]][0]
                    for node in current_nodes
                ],
                y=[
                    positions[node["id"]][1]
                    for node in current_nodes
                ],
                mode="markers+text",
                text=labels ,
                textposition="top center",
                marker={
                    "size": 35 if depth == 0 else 22,
                    "color": (
                        "#232f3e"
                        if depth == 0
                        else "#ff9900"
                    ),
                },
                hovertemplate="%{text}<extra></extra>",
                showlegend=False ,
            )
        )

    figure.update_layout(
        height=550,
        margin={
            "l": 10,
            "r": 10,
            "t": 20,
            "b": 20,
        },
        xaxis={"visible": False},
        yaxis={"visible": False},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )

    return figure

 #display the graphs
def display_dataset_graphs():
   
    st.subheader("Dataset Graphs")
    st.caption(
        "These graphs were generated from the project dataset."
    )

    for start_index in range(0, len(GRAPH_FILES), 2):
     
        left_column, right_column = st.columns(2)

        graph_pair = GRAPH_FILES[
            start_index:start_index + 2
        ]

        for column, graph_info in zip(
            [left_column, right_column],
            graph_pair,
        ):
            file_name, graph_title = graph_info
            graph_path = BUILD_FOLDER / file_name

            with column:
                if graph_path.exists():
                    st.image(
                        str(graph_path),
                        caption=graph_title,
                        use_container_width=True,
                    )
                else:
                    st.warning(
                        f"Could not find {file_name}."
                    )


def display_overall_view(recommender, category_history, top_k):
    import plotly.graph_objects as go

    if isinstance(category_history, str):
        category_history = [category_history]

    history_label = " → ".join(category_history)
    st.subheader(f"Recommendations after: {history_label}")

    recommendations = recommender.get_recommendations(
        history=category_history,
        top_k=top_k,
    )

    if recommendations.empty:
        st.warning("Sorry, no recommendations were generated.")
    else:
        st.write("Top suggested categories:")
        for rank, row in enumerate(recommendations.itertuples(), start=1):
            st.write(f"{rank}. **{row.category}** — {row.probability:.2%} probability")

        st.subheader("Recommendation Probabilities")

        # Sorted horizontal Plotly bar chart (prevents alphabetical sorting & label truncation)
        plot_df = recommendations.iloc[::-1].copy()
        fig = go.Figure(
            go.Bar(
                x=plot_df["probability"] * 100,
                y=plot_df["category"],
                orientation="h",
                marker_color="#ff9900",
                text=[f"{p:.1%}" for p in plot_df["probability"]],
                textposition="outside",
            )
        )
        fig.update_layout(
            height=300,
            margin={"l": 10, "r": 50, "t": 10, "b": 20},
            xaxis={"title": "Normalized Probability (%)", "range": [0, max(plot_df["probability"]) * 120]},
            yaxis={"title": ""},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)

        display_table = recommendations.copy()
        display_table.insert(0, "Rank", range(1, len(display_table) + 1))
        display_table["probability"] = display_table["probability"].map(lambda value: f"{value:.2%}")
        st.dataframe(display_table, hide_index=True, use_container_width=True)

    st.divider()
    #display the generated  graphs
    display_dataset_graphs()


def display_probability_tree(
    recommender,
    category_history ,
    levels ,
    top_k,
):
    st.subheader("Recommendation Probability Tree")

    nodes, edges = recommender.build_tree(
        history = category_history,
        levels =1,
        top_k =5 ,
    )

    tree_figure = create_tree_figure(nodes,edges)

    st.plotly_chart(
        tree_figure,
        use_container_width=True,
    )


def display_model_information(recommender):
    st.subheader("Model Information")

    st.write(
        "The GUI uses the saved next-category classifier."
    )

    st.code(
        "data/models/next_category_sequence.npz"
    )

    st.write(
        f"Number of categories: "
        f"{len(recommender.categories)}"
    )

    st.caption(
        "No external AI API is called while the GUI is running."
    )


def main():
    set_page_style()

    st.markdown(
        """
        <div class="amazon-header">
            <h1>
                Amazon <span>Product Relevance</span>
            </h1>
            <p>
                Explore which product categories customers may interact with next.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        with st.spinner("Loading recommendation model…"):
            recommender = load_recommender()
    except Exception:
        logging.getLogger(__name__).exception("Failed to load the recommendation model")
        st.error(
            "Could not load the recommendation model. Check that the GUI dependencies "
            "are installed and data/models/next_category_sequence.npz is available. "
            "See the terminal for full error details."
        )
        st.stop()

    st.subheader("Enter the ordered category history")
    st.caption(
        "Add categories in the order the customer interacted with them."
    )

    if "history_length" not in st.session_state:
        st.session_state.history_length = 1

    add_column, remove_column = st.columns(2)

    with add_column:
        if st.button("＋ Add category"):
            st.session_state.history_length += 1
            st.rerun()

    with remove_column:
        if st.button("− Remove last category"):
            if st.session_state.history_length > 1:
                st.session_state.history_length -= 1
                st.rerun()

  
    category_history = []

    for position in range(
        st.session_state.history_length
    ):
        category = st.selectbox(
            f"Category {position + 1}",
            recommender.categories ,
            key=f"history_category_{position}",
        )

        category_history.append(category)

    overall_tab, tree_tab, model_tab = st.tabs(
        [
            "Overall View",
            "Probability Tree",
            "Model Information",
        ]
    )

    with overall_tab:
        display_overall_view(
            recommender,
            category_history,
            TOP_K,
        )

    with tree_tab:
        display_probability_tree(
            recommender,
            category_history,
            1,
            TOP_K,
        )

    with model_tab:
        display_model_information(recommender)


if __name__ == "__main__":
    main()


