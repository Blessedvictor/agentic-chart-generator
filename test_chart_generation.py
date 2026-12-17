from pathlib import Path
from data_loader import load_and_prepare_data
from chart_generator import generate_chart_code


def main():
    # Load our coffee sales dataset
    df = load_and_prepare_data(
        "data/coffee_sales.csv"
    )

    # Define what we want the AI to create
    instruction = (
        "Create a bar chart comparing the total "
        "coffee sales value in Q1 2024 and Q1 2025. "
        "Calculate sales value using the sum of price."
    )

    # Define the output location
    output_path = "outputs/chart_v1.png"

    # Ask Gemini to generate chart code
    response = generate_chart_code(
        instruction=instruction,
        df=df,
        output_path=output_path
    )

    # Save the generated response for inspection
    Path("outputs").mkdir(parents=True, exist_ok=True)
    Path("outputs/chart_v1_code.txt").write_text(
        response,
        encoding="utf-8"
    )

    print("Generated chart code saved to outputs/chart_v1_code.txt")
    print("\nGENERATED CODE:\n")
    print(response)


if __name__ == "__main__":
    main()
