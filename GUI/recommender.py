import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


#Project folders and files
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_FOLDER = PROJECT_ROOT / "src" / "retail-therapy"

MODEL_FILE = (
    PROJECT_ROOT/ "data"/ "models"/ "next_category_sequence.npz"
)

TAXONOMY_FILE = SOURCE_FOLDER / "product_taxonomy.json"


#import the classifier files
source_path = str(SOURCE_FOLDER)

if source_path not in sys.path:
    sys.path.insert(0, source_path)

from next_category import load_model, predict_next


def load_taxonomy():
    """Load the category-to-ID mapping used by the model."""
    with TAXONOMY_FILE.open(encoding="utf-8") as file:
        return json.load(file)


class Recommender:

    def __init__(self):
        
        #Load the category names and their numeric IDs
        self.taxonomy = load_taxonomy()

        self.id_to_category ={
            category_id: category
            for category, category_id in self.taxonomy.items()
        }

        #Load the trained model once when the app starts.
        self.model = load_model(MODEL_FILE)

        #categories used by the GUI dropdown.
        self.categories = list(self.taxonomy.keys())

    def _predict_history(self, history):
        #create one model event for each category that are in user's history
        category_ids = np.full(
            (len(history), 3),
            255,
            dtype=np.uint8,
        )

        category_weights = np.zeros(
            (len(history), 3),
            dtype=np.float32,
        )

        for row_number, category in enumerate(history):
            category_ids[row_number, 0] = self.taxonomy[category]
            category_weights[row_number, 0] = 1.0

        return predict_next(
            self.model,
            category_ids,
            category_weights,
        )


    def get_recommendations(
        self,
        history,
        top_k=5,
        exclude=None,
    ):
        """Return recommendations based on the full ordered history."""

        if isinstance(history, str):
            history = [history]

        history = list(history)

        if not history:
            return pd.DataFrame(
                columns=[
                    "category",
                    "probability",
                    "relevance",
                ]
            )

        # Predict once using the complete history.
        probabilities = self._predict_history(history)

        excluded_categories = set(history)
        excluded_categories.update(exclude or [])

        recommendation_rows = []

        for category_id, probability in enumerate(probabilities):
            predicted_category = self.id_to_category[category_id]

            if predicted_category in excluded_categories:
                continue

            recommendation_rows.append({
                "category": predicted_category,
                "probability": float(probability),
            })

        recommendations = pd.DataFrame(
            recommendation_rows,
            columns=["category", "probability"],
        )

        if recommendations.empty:
            return recommendations

        recommendations = (
            recommendations
            .sort_values(
                by="probability",
                ascending=False,
            )
            .head(top_k)
            .reset_index(drop=True)
        )

        #Normalize only the displayed recommendations.
        probability_total = recommendations["probability"].sum()

        if probability_total > 0:
            recommendations["probability"] = (recommendations["probability"]/ probability_total)

        recommendations["relevance"] = (
            recommendations["probability"]
        )

        return recommendations



    def build_tree(self, history, levels=1, top_k=5):
        """Build a recommendation tree using the complete history."""

        if isinstance(history, str):
            history = [history]

        history = list(history)

        root_node = {
            "id": "root",
            "label": " → ".join(history),
            "history": history,
            "depth": 0,
            "parent": None,
            "probability": 1.0,
            "relevance": 1.0,
            "path_probability": 1.0,
        }

        nodes = [root_node]
        edges = []

        def expand_node(parent_node, previous_categories):
            if parent_node["depth"] >=levels:
                return

            recommendations = self.get_recommendations(
                history=parent_node["history"],
                top_k=top_k,
                exclude=previous_categories,
            )

            for recommendation in recommendations.itertuples():
                next_history = (
                    parent_node["history"]
                    + [recommendation.category]
                )

                child_node = {
                    "id": (
                        f"{parent_node['id']}"
                        f">{recommendation.category}"
                    ),
                    "label": recommendation.category,
                    "history": next_history,
                    "depth": parent_node["depth"] + 1,
                    "parent": parent_node["id"],
                    "probability": float(
                        recommendation.probability
                    ),
                    "relevance": float(
                        recommendation.relevance
                    ),
                    "path_probability": (
                        parent_node["path_probability"]
                        * float(recommendation.probability)
                    ),
                }

                nodes.append(child_node )

                edges.append({
                    "source": parent_node["id"],
                    "target": child_node["id"],
                })

                expand_node(
                    child_node,
                    previous_categories
                    | {recommendation.category},
                )

            expand_node(
                root_node,
                set(history),
            )

        return nodes,edges


