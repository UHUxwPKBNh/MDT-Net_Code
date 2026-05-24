"""
Rule-based personalised intervention recommendation (Section 4.3, Table 7).

Maps the predicted risk category and SHAP-derived deficit profile to one or
more evidence-based intervention strategies from the knowledge base.
"""

import argparse
import json
from dataclasses import dataclass, field
from typing import Dict, List


KNOWLEDGE_BASE = [
    {
        "category": "Environmental Enrichment",
        "domain": ["vocabulary", "pragmatics"],
        "risk_levels": ["typical", "mild"],
        "delivery": "Home-based",
        "frequency": "Daily",
    },
    {
        "category": "Dialogic Reading",
        "domain": ["vocabulary", "narrative"],
        "risk_levels": ["mild"],
        "delivery": "Parent-mediated",
        "frequency": "3-5x weekly",
    },
    {
        "category": "Responsive Interaction Training",
        "domain": ["turn_taking", "joint_attention"],
        "risk_levels": ["mild", "moderate"],
        "delivery": "Coached sessions",
        "frequency": "Weekly",
    },
    {
        "category": "Focused Language Stimulation",
        "domain": ["grammar", "vocabulary"],
        "risk_levels": ["moderate"],
        "delivery": "Clinician-guided",
        "frequency": "2x weekly",
    },
    {
        "category": "Direct Speech Therapy",
        "domain": ["articulation", "syntax"],
        "risk_levels": ["moderate", "severe"],
        "delivery": "Clinical setting",
        "frequency": "2-3x weekly",
    },
    {
        "category": "Intensive Comprehensive Program",
        "domain": ["multiple"],
        "risk_levels": ["severe"],
        "delivery": "Multidisciplinary",
        "frequency": "Daily",
    },
]


def recommend(risk_category: str, deficit_profile: Dict[str, float],
              top_k: int = 3) -> List[Dict]:
    """Select intervention strategies matching risk + deficits.

    Args:
        risk_category: one of {"typical", "mild", "moderate", "severe"}.
        deficit_profile: mapping from domain -> deficit severity in [0, 1].
        top_k: maximum number of strategies to return.
    """
    candidates = []
    for entry in KNOWLEDGE_BASE:
        if risk_category not in entry["risk_levels"]:
            continue
        # Score by aggregating the deficit severity over the domains this
        # strategy targets.
        score = 0.0
        for d in entry["domain"]:
            score += deficit_profile.get(d, 0.0)
        candidates.append((score, entry))

    candidates.sort(key=lambda x: x[0], reverse=True)
    return [c[1] for c in candidates[:top_k]]


def main(child_id):
    # In a real deployment this would call the trained model and SHAP module.
    # For demonstration we use a representative deficit profile.
    example_profile = {
        "vocabulary": 0.78,
        "grammar": 0.42,
        "pragmatics": 0.55,
        "articulation": 0.20,
        "turn_taking": 0.61,
        "joint_attention": 0.33,
        "narrative": 0.49,
        "syntax": 0.28,
        "multiple": 0.50,
    }
    recommended_risk = "moderate"
    plans = recommend(recommended_risk, example_profile, top_k=3)
    output = {
        "child_id": child_id,
        "predicted_risk_category": recommended_risk,
        "deficit_profile": example_profile,
        "recommended_strategies": plans,
    }
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--child-id", required=True)
    args = parser.parse_args()
    main(args.child_id)
