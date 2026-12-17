from pathlib import Path
from data_loader import load_and_prepare_data
from orchestrator import decide_action
from data_analyst import answer_question
from chart_generator import generate_chart_code
from chart_executor import extract_python_code, execute_generated_code
from reflection import reflect_on_chart


def _next_run_prefix(outputs_dir: Path) -> str:
    """Return an unused run prefix (e.g. 'run_001') in outputs/."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    index = 1
    while (
        (outputs_dir / f"run_{index:03d}_v1.png").exists()
        or (outputs_dir / f"run_{index:03d}_v2.png").exists()
    ):
        index += 1
    return f"run_{index:03d}"


def _request_approval(prompt_text: str) -> bool:
    """Prompt the user to type YES before executing generated code."""
    return input(prompt_text).strip() == "YES"


def run_chart_pipeline(instruction: str, df) -> None:
    """Run generate -> approve/execute V1 -> reflect -> approve/execute V2."""
    outputs_dir = Path("outputs")
    prefix = _next_run_prefix(outputs_dir)

    v1_img = f"outputs/{prefix}_v1.png"
    v1_code_file = outputs_dir / f"{prefix}_v1_code.txt"
    v2_img = f"outputs/{prefix}_v2.png"
    v2_code_file = outputs_dir / f"{prefix}_v2_code.txt"

    print("\n[1/4] Generating Chart V1 code...")
    code_v1 = generate_chart_code(
        instruction=instruction,
        df=df,
        output_path=v1_img,
    )
    v1_code_file.write_text(code_v1, encoding="utf-8")

    print("\nGENERATED PYTHON CODE (V1):\n")
    print(code_v1)

    if not _request_approval("\nType YES to execute Chart V1 code: "):
        print("Chart V1 execution cancelled.")
        return

    print("\n[2/4] Validating and executing Chart V1...")
    execute_generated_code(code=code_v1, df=df, output_path=v1_img)
    print(f"Chart V1 saved to: {v1_img}")

    print("\n[3/4] Reflecting on Chart V1 to design improvements...")
    feedback, raw_code_v2 = reflect_on_chart(
        chart_path=v1_img,
        instruction=instruction,
        df=df,
        code_v1=code_v1,
        output_path=v2_img,
    )
    v2_code_file.write_text(raw_code_v2, encoding="utf-8")

    print("\nREFLECTION FEEDBACK:\n")
    print(feedback)

    code_v2 = extract_python_code(raw_code_v2)
    print("\nIMPROVED PYTHON CODE (V2):\n")
    print(code_v2)

    if not _request_approval("\nType YES to execute Chart V2 code: "):
        print("Chart V2 execution cancelled.")
        return

    print("\n[4/4] Validating and executing Chart V2...")
    execute_generated_code(code=code_v2, df=df, output_path=v2_img)
    print(f"Chart V2 saved to: {v2_img}")


def main():
    df = load_and_prepare_data("data/coffee_sales.csv")

    print("\nCOFFEE SALES AGENTIC ASSISTANT")
    print("=" * 40)
    print(f"Dataset loaded: {len(df)} transactions")
    print("Ask a question or request a chart (type 'exit' to quit).")

    while True:
        user_request = input("\nYou: ").strip()

        if user_request.lower() in {"exit", "quit", "stop"}:
            print("\nGoodbye!")
            break

        if not user_request:
            print("Please enter a question or chart instruction.")
            continue

        try:
            decision = decide_action(user_request)
            action = decision["action"]

            if action == "clarify":
                message = decision["message"] or "Could you clarify what you would like to analyze or visualize?"
                print(f"\nAssistant:\n{message}")
                continue

            if action in {"answer", "answer_and_chart"}:
                question = decision["analysis_question"] or user_request
                answer = answer_question(question=question, df=df)
                print(f"\nAnalyst:\n{answer}")

            if action in {"chart", "answer_and_chart"}:
                instruction = decision["chart_instruction"] or user_request
                run_chart_pipeline(instruction=instruction, df=df)
        except Exception as exc:
            print(f"\nError: {exc}")


if __name__ == "__main__":
    main()
