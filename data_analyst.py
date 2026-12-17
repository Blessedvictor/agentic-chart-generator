import json
import re
import pandas as pd
from llm_client import generate_text, MODEL_NAME

# Available analysis operations
ALLOWED_METRICS = {
    "sales_value",
    "transaction_count",
    "average_price",
}

ALLOWED_GROUPS = {
    None,
    "year",
    "quarter",
    "month",
    "coffee_name",
    "cash_type",
}

ALLOWED_FILTERS = {
    "year",
    "quarter",
    "month",
    "cash_type",
    "coffee_name",
}


def extract_json(response: str) -> dict:
    """
    Extract a JSON object from Gemini's response.
    """
    fence_match = re.search(
        r"```(?:json)?\s*(\{[\s\S]*?\})\s*```",
        response,
    )
    if fence_match:
        return json.loads(fence_match.group(1))

    brace_match = re.search(r"\{[\s\S]*\}", response)
    if brace_match:
        return json.loads(brace_match.group(0))

    raise ValueError("Could not find a valid JSON object in model response.")


def create_analysis_plan(
    question: str,
    df: pd.DataFrame,
    model: str = MODEL_NAME,
) -> dict:
    """
    Convert a natural-language question into a structured analysis plan.
    """
    years = sorted(int(y) for y in df["year"].dropna().unique())
    coffee_names = sorted(str(c) for c in df["coffee_name"].dropna().unique())
    cash_types = sorted(str(c) for c in df["cash_type"].dropna().unique())

    prompt = f"""You are a data analyst translating a user question into a structured JSON query plan.

Available metrics: {sorted(ALLOWED_METRICS)}
Available group_by values: [null, "year", "quarter", "month", "coffee_name", "cash_type"]
Available filter keys: {sorted(ALLOWED_FILTERS)}

Known dataset values:
- years: {years}
- quarters: [1, 2, 3, 4]
- months: [1..12]
- coffee_name values: {coffee_names}
- cash_type values: {cash_types}

User question:
{question}

Return ONLY a valid JSON object with this exact structure:
{{
    "metric": "sales_value",
    "group_by": null,
    "filters": {{
        "year": null,
        "quarter": null,
        "month": null,
        "cash_type": null,
        "coffee_name": null
    }},
    "sort": "descending",
    "limit": 10
}}
"""

    response = generate_text(prompt=prompt, model=model)
    plan = extract_json(response)
    return _validate_plan(plan)


def _validate_plan(plan: dict) -> dict:
    """Validate and normalize an analysis plan against allowed operations."""
    if not isinstance(plan, dict):
        raise ValueError("Analysis plan must be a JSON object.")

    metric = plan.get("metric")
    if metric not in ALLOWED_METRICS:
        raise ValueError(
            f"Unsupported metric: {metric!r}. Allowed: {sorted(ALLOWED_METRICS)}"
        )

    group_by = plan.get("group_by")
    if group_by not in ALLOWED_GROUPS:
        raise ValueError(
            f"Unsupported group_by: {group_by!r}."
        )

    raw_filters = plan.get("filters") or {}
    if not isinstance(raw_filters, dict):
        raise ValueError("Plan 'filters' must be a dictionary.")

    unknown_filters = set(raw_filters.keys()) - ALLOWED_FILTERS
    if unknown_filters:
        raise ValueError(f"Unsupported filter keys: {sorted(unknown_filters)}")

    normalized_filters = {key: raw_filters.get(key) for key in ALLOWED_FILTERS}

    sort_order = plan.get("sort", "descending")
    if sort_order not in {"ascending", "descending", None}:
        sort_order = "descending"

    limit = plan.get("limit", 10)
    if limit is not None:
        limit = max(1, int(limit))

    return {
        "metric": metric,
        "group_by": group_by,
        "filters": normalized_filters,
        "sort": sort_order,
        "limit": limit,
    }


def execute_analysis(df: pd.DataFrame, plan: dict) -> dict:
    """
    Validate the analysis plan and execute deterministic Pandas calculations.
    """
    validated = _validate_plan(plan)
    filtered_df = df.copy()

    for col, val in validated["filters"].items():
        if val is None:
            continue
        if col in {"year", "quarter", "month"}:
            filtered_df = filtered_df[filtered_df[col] == int(val)]
        else:
            filtered_df = filtered_df[
                filtered_df[col].astype(str).str.lower() == str(val).strip().lower()
            ]

    metric = validated["metric"]
    group_by = validated["group_by"]
    row_count = int(len(filtered_df))

    if group_by is None:
        if row_count == 0:
            value = 0 if metric == "transaction_count" else 0.0
        elif metric == "sales_value":
            value = round(float(filtered_df["price"].sum()), 2)
        elif metric == "transaction_count":
            value = row_count
        else:  # average_price
            value = round(float(filtered_df["price"].mean()), 2)

        return {
            "metric": metric,
            "group_by": None,
            "filters": validated["filters"],
            "matching_records": row_count,
            "value": value,
        }

    grouped = filtered_df.groupby(group_by)["price"]
    if metric == "sales_value":
        series = grouped.sum().round(2)
    elif metric == "transaction_count":
        series = grouped.count()
    else:  # average_price
        series = grouped.mean().round(2)

    ascending = validated["sort"] == "ascending"
    series = series.sort_values(ascending=ascending)
    if validated["limit"] is not None:
        series = series.head(validated["limit"])

    breakdown = [
        {
            group_by: int(k) if hasattr(k, "item") and isinstance(k.item(), int) else k,
            metric: int(v) if metric == "transaction_count" else round(float(v), 2),
        }
        for k, v in series.items()
    ]

    return {
        "metric": metric,
        "group_by": group_by,
        "filters": validated["filters"],
        "matching_records": row_count,
        "breakdown": breakdown,
    }


def explain_results(
    question: str,
    plan: dict,
    results: dict,
    model: str = MODEL_NAME,
) -> str:
    """
    Ask Gemini to explain the deterministic Pandas results in plain language.
    """
    prompt = f"""You are a helpful coffee sales data analyst.
Answer the user's question clearly and concisely based ONLY on the verified calculation results below.
Do not invent or modify any numbers. Format currency values in USD ($) with two decimal places where appropriate.

User question:
{question}

Executed analysis plan:
{json.dumps(plan, indent=2)}

Calculated Pandas results:
{json.dumps(results, indent=2)}
"""
    return generate_text(prompt=prompt, model=model)


def answer_question(
    question: str,
    df: pd.DataFrame,
    model: str = MODEL_NAME,
) -> str:
    """
    Full analyst pipeline: interpret question -> run Pandas analysis -> explain results.
    """
    plan = create_analysis_plan(question=question, df=df, model=model)
    results = execute_analysis(df=df, plan=plan)
    return explain_results(
        question=question,
        plan=plan,
        results=results,
        model=model,
    )
