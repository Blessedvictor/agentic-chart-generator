from pathlib import Path
from data_loader import load_and_prepare_data
from chart_executor import (
    extract_python_code,
    execute_generated_code,
)


def main():
    # 1. Load the dataset
    df = load_and_prepare_data(
        "data/coffee_sales.csv"
    )

    # 2. Locate the improved code
    code_path = Path(
        "outputs/chart_v2_code.txt"
    )
    if not code_path.exists():
        raise FileNotFoundError(
            "Improved chart code was not found. "
            "Run test_reflection.py first."
        )

    # 3. Read Gemini's improved response
    response = code_path.read_text(
        encoding="utf-8"
    )

    # 4. Extract the Python code
    code = extract_python_code(response)

    # 5. Display the improved code for human inspection
    print("\nIMPROVED PYTHON CODE:\n")
    print(code)

    # 6. Request human approval before execution
    approval = input(
        "\nType YES to execute this code: "
    ).strip()
    if approval != "YES":
        print("Execution cancelled.")
        return

    # 7. Validate and execute the approved code
    output_path = "outputs/chart_v2.png"
    chart_file = execute_generated_code(
        code=code,
        df=df,
        output_path=output_path,
    )
    print(f"\nChart V2 successfully created at: {chart_file}")


if __name__ == "__main__":
    main()
