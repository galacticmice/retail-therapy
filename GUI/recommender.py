from pathlib import Path

import pandas as pd

from time import perf_counter

#trace function to investigate where does loading data slow down
def trace(message, start_time=None):
    if start_time is None:
        print(f"[START] {message}", flush=True)
        return perf_counter()

    elapsed = perf_counter() - start_time
    print(
        f"[DONE] {message}: {elapsed:.2f} seconds",
        flush=True,
    )


DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "events_dataset.parquet"
)


def load_interactions(path=DATA_PATH):
    start = trace("Reading Parquet file")

    events = pd.read_parquet(
        path,
        columns=[
            "user_id",
            "parent_asin",
            "category",
            "timestamp",
        ],
    )

    trace("Reading Parquet file", start)

    start = trace("Cleaning and sorting events")

    events = events.rename(
        columns={"parent_asin": "asin"}
    )

    events["timestamp"] = pd.to_datetime(
        events["timestamp"],
        unit="ms",
        errors="coerce",
    )

    events = events.dropna(
        subset=[
            "user_id",
            "asin",
            "category",
            "timestamp",
        ]
    )

    events = events.sort_values(
        ["user_id", "timestamp"]
    )

    trace("Cleaning and sorting events", start)

    return events.reset_index(drop=True)


def load_products(path=DATA_PATH):
    interactions = load_interactions(path)

    return (
        interactions[
            ["asin", "category"]
        ]
        .drop_duplicates()
        .reset_index(drop=True)
    )


class Recommender:

    def __init__(
        self,
        products,
        interactions,
        window=2,
    ):
        self.window = window
        self.events = interactions
        self.categories = sorted(
            self.events["category"].unique()
        )
        self.transitions = self._build_transitions()

    def _build_transitions(self):
        start = trace("Building category transitions")

        transition_tables = []

        for step in range(1, self.window + 1):
            table = self.events[
                ["user_id", "category"]
            ].copy()

            table["target"] = (
                self.events
                .groupby("user_id")["category"]
                .shift(-step)
            )

            table = table.dropna(
                subset=["target"]
            )

            table = table[
                table["category"]
                != table["target"]
            ]

            table = table.rename(
                columns={"category": "source"}
            )

            transition_tables.append(
                table[
                    [
                        "user_id",
                        "source",
                        "target",
                    ]
                ]
            )

        transitions = pd.concat(
            transition_tables,
            ignore_index= True,
        )

        transitions = transitions.drop_duplicates(
            [
                "user_id",
                "source",
                "target",
            ]
        )

        trace("Building category transitions", start)

        return transitions

    @staticmethod
    def _as_list(sources):
        if isinstance(sources, str):
            return [sources]

        return list(sources)

    def source_user_count(self, sources):
        sources = self._as_list(sources)

        return self.events[
            self.events["category"].isin(sources)
        ]["user_id"].nunique()

    def rank_next(
        self,
        sources,
        min_users=1,
        min_relevance=0.0,
        exclude=None,
        **kwargs,
    ):
        sources = self._as_list(sources)
        excluded = set(sources)

        if exclude:
            excluded.update(exclude)

        transitions = self.transitions[
            self.transitions["source"].isin(sources)
        ]

        transitions = transitions[
            ~transitions["target"].isin(excluded)
        ]

        if transitions.empty:
            return pd.DataFrame()

        ranked = (
            transitions
            .groupby("target")["user_id"]
            .nunique()
            .reset_index(name="users")
        )

        ranked = ranked[
            ranked["users"] >= min_users
        ]

        if ranked.empty:
            return pd.DataFrame()

        total_users = self.source_user_count(
            sources
        )

        ranked["user_share"] = (
            ranked["users"] / total_users
        )

        ranked["relevance"] = (
            ranked["user_share"]
            / ranked["user_share"].sum()
        )

        ranked = ranked[
            ranked["relevance"] >= min_relevance
        ]

        return (
            ranked
            .sort_values(
                "relevance",
                ascending=False,
            )
            .reset_index(drop=True)
            .rename(
                columns={"target": "category"}
            )
        )

    def build_tree(
        self,
        sources,
        levels,
        top_k,
        **rank_kwargs,
    ):
        sources = self._as_list(sources)

        nodes = [
            {
                "id": "root",
                "label": " + ".join(sources),
                "sources": sources,
                "depth": 0,
                "parent": None,
                "relevance": 1.0,
                "path_relevance": 1.0,
                "users": None,
            }
        ]

        edges = []

        def expand(parent, visited):
            if parent["depth"] >= levels:
                return

            recommendations = self.rank_next(
                parent["sources"],
                exclude=visited,
                **rank_kwargs,
            ).head(top_k)

            for row in recommendations.itertuples():
                node = {
                    "id": f"{parent['id']}>{row.category}",
                    "label": row.category,
                    "sources": [row.category],
                    "depth": parent["depth"] + 1,
                    "parent": parent["id"],
                    "relevance": float(row.relevance),
                    "path_relevance": (
                        parent["path_relevance"]
                        * float(row.relevance)
                    ),
                    "users": int(row.users),
                }

                nodes.append(node)

                edges.append(
                    {
                        "source": parent["id"],
                        "target": node["id"],
                    }
                )

                expand(
                    node,
                    visited | {row.category},
                )

        expand(nodes[0], set(sources))

        return nodes, edges

    def explain(self, sources, row):
        sources = self._as_list(sources)
        total_users = self.source_user_count(sources)

        return (
            f"{row.users} of {total_users} users who "
            f"interacted with {' + '.join(sources)} "
            f"later interacted with {row.category} "
            f"within the next {self.window} interactions."
        )