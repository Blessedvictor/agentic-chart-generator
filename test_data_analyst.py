from data_loader import load_and_prepare_data
from data_analyst import answer_question


def main():
    # Load coffee sales dataset
    df = load_and_prepare_data(
        "data/coffee_sales.csv"
    )

    print("\nCOFFEE SALES AI ANALYST")
    print("=" * 40)
    print("\nDataset loaded successfully.")
    print(f"Total records: {len(df)}")

    while True:
        print("\nAsk a question about coffee sales.")
        question = input(
            "\nYou: "
        ).strip()

        if question.lower() in {"exit", "quit", "stop"}:
            print("\nGoodbye!")
            break

        if not question:
            print("Please enter a question.")
            continue

        try:
            response = answer_question(
                question=question,
                df=df,
            )
            print(f"\nAnalyst:\n{response}")
        except Exception as exc:
            print(f"\nError answering question: {exc}")


if __name__ == "__main__":
    main()
