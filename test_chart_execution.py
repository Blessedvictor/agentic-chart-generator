from pathlib import Path
from data_loader import load_and_prepare_data
from chart_executor import (
    extract_python_code,
    execute_generated_code,
)


def main():
    # 1. Load our coffee dataset
    df = load_and_prepare_data(
        "data/coffee_sales.csv"
    )

    # 2. Locate Gemini's generated response
    response_path = Path(
        "outputs/chart_v1_code.txt"
    )
    if not response_path.exists():
        raise FileNotFoundError(
            "Run test_chart_generation.py first."
        )

    # 3. Read the generated response
    response = response_path.read_text(
        encoding="utf-8"
    )

    # 4. Extract the Python code
    code = extract_python_code(response)

    # 5. Display code for human inspection
    print("\nGENERATED PYTHON CODE:\n")
    print(code)

    # 6. Request human approval before execution
    approval = input(
        "\nType YES to execute this code: "
    ).strip()
    if approval != "YES":
        print("Execution cancelled.")
        return

    # 7. Validate and execute the approved code
    output_path = "outputs/chart_v1.png"
    chart_file = execute_generated_code(
        code=code,
        df=df,
        output_path=output_path,
    )
    print(f"\nChart successfully created at: {chart_file}")


if __name__ == "__main__":
    main()
