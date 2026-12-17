from pathlib import Path
from data_loader import load_and_prepare_data
from reflection import reflect_on_chart


def main():
    # 1. Check that the first chart exists
    chart_path = Path(
        "outputs/chart_v1.png"
    )
    code_path = Path(
        "outputs/chart_v1_code.txt"
    )
    if not chart_path.exists():
        raise FileNotFoundError(
            "Chart V1 does not exist. Complete Stage 5 first."
        )
    if not code_path.exists():
        raise FileNotFoundError(
            "Original chart code does not exist."
        )

    # 2. Load the dataset
    df = load_and_prepare_data(
        "data/coffee_sales.csv"
    )

    # 3. Read the original generated code
    code_v1 = code_path.read_text(
        encoding="utf-8"
    )

    # 4. Run reflection on Chart V1
    instruction = (
        "Create a bar chart comparing the total "
        "coffee sales value in Q1 2024 and Q1 2025. "
        "Calculate sales value using the sum of price."
    )
    output_path = "outputs/chart_v2.png"

    feedback, code_v2 = reflect_on_chart(
        chart_path=str(chart_path),
        instruction=instruction,
        df=df,
        code_v1=code_v1,
        output_path=output_path,
    )

    # 5. Print reflection feedback
    print("\nREFLECTION FEEDBACK:\n")
    print(feedback)

    # 6. Save the improved code for Stage 7 execution
    v2_code_path = Path("outputs/chart_v2_code.txt")
    v2_code_path.write_text(
        code_v2,
        encoding="utf-8",
    )
    print(f"\nImproved chart code saved to: {v2_code_path}")


if __name__ == "__main__":
    main()
