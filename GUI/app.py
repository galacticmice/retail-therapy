import streamlit as st
import plotly.graph_objects as go

from recommender import (
    Recommender,
    load_interactions,
    load_products,
)


st.set_page_config(
    page_title="Product Relevance",
    page_icon="🛒",
    layout="wide",
)


@st.cache_data
def load_data():
    products = load_products()
    interactions = load_interactions()

    return products, interactions


@st.cache_resource
def create_recommender(window):
    products, interactions = load_data()

    return Recommender(
        products,
        interactions,
        window=window,
    )


def draw_tree(nodes, edges):
    positions = {}

    # Give each node a simple x and y position
    for depth in range(4):
        level_nodes = [
            node
            for node in nodes
            if node["depth"] == depth
        ]

        for index, node in enumerate(level_nodes):
            positions[node["id"]] = (
                depth,
                -index,
            )

    figure = go.Figure()

    # Draw lines between connected nodes
    for edge in edges:
        start = positions[edge["source"]]
        end = positions[edge["target"]]

        figure.add_trace(
            go.Scatter(
                x=[start[0], end[0]],
                y=[start[1], end[1]],
                mode="lines",
                line={
                    "color": "gray",
                    "width": 1,
                },
                showlegend=False,
                hoverinfo="skip",
            )
        )

    # Draw the product/category nodes
    for depth in range(4):
        level_nodes = [
            node
            for node in nodes
            if node["depth"] == depth
        ]

        if not level_nodes:
            continue

        labels = []

        for node in level_nodes:
            if depth == 0:
                labels.append(node["label"])
            else:
                labels.append(
                    f"{node['label']}<br>"
                    f"{node['relevance']:.1%}"
                )

        figure.add_trace(
            go.Scatter(
                x=[
                    positions[node["id"]][0]
                    for node in level_nodes
                ],
                y=[
                    positions[node["id"]][1]
                    for node in level_nodes
                ],
                mode="markers+text",
                text=labels,
                textposition="top center",
                marker={
                    "size": 30 if depth == 0 else 20,
                    "color": (
                        "#ff9900"
                        if depth == 0
                        else "#007185"
                    ),
                },
                showlegend=False,
                hoverinfo="text",
            )
        )

    figure.update_layout(
        height=500,
        margin={
            "l": 20,
            "r": 20,
            "t": 20,
            "b": 20,
        },
        xaxis={
            "visible": False,
        },
        yaxis={
            "visible": False,
        },
        plot_bgcolor="white",
        paper_bgcolor="white",
    )

    return figure


# Sidebar controls
st.sidebar.header("Settings")

window = st.sidebar.slider(
    "Look-ahead window",
    min_value=1,
    max_value=5,
    value=2,
)

top_k = st.sidebar.slider(
    "Categories per level",
    min_value=1,
    max_value=5,
    value=5,
)

levels = st.sidebar.slider(
    "Recommendation levels",
    min_value=1,
    max_value=3,
    value=2,
)

minimum_users = st.sidebar.number_input(
    "Minimum supporting customers",
    min_value=1,
    value=20,
)


# Load the real Parquet data
products, interactions = load_data()
recommender = create_recommender(window)


# Page title
st.title("Amazon Product Relevance")
st.write(
    "Explore which categories users interact with "
    "after viewing another category."
)


# Category search and selection
selected_category = st.selectbox(
    "Select a product category",
    recommender.categories,
)


# Calculate recommendations
recommendations = recommender.rank_next(
    selected_category,
    min_users=minimum_users,
)


if recommendations.empty:
    st.warning(
        "No recommendations were found. "
        "Try lowering the minimum customer value."
    )
    st.stop()


# Summary table
st.subheader(
    f"Categories observed after {selected_category}"
)

display_table = recommendations[
    [
        "category",
        "users",
        "user_share",
        "relevance",
    ]
].copy()

display_table = display_table.rename(
    columns={
        "category": "Next Category",
        "users": "Customers",
        "user_share": "Customer Share",
        "relevance": "Probability",
    }
)

display_table["Customer Share"] = (
    display_table["Customer Share"] * 100
).round(2)

display_table["Probability"] = (
    display_table["Probability"] * 100
).round(2)

st.dataframe(
    display_table.head(top_k),
    use_container_width=True,
    hide_index=True,
)


# Probability tree
st.subheader("Recommendation Tree")

nodes, edges = recommender.build_tree(
    selected_category,
    levels=levels,
    top_k=top_k,
    min_users=minimum_users,
)

st.plotly_chart(
    draw_tree(nodes, edges),
    use_container_width=True,
)


# Dataset summary
st.subheader("Dataset Summary")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Categories",
    len(recommender.categories),
)

col2.metric(
    "Customers",
    interactions["user_id"].nunique(),
)

col3.metric(
    "Interactions",
    len(interactions),
)