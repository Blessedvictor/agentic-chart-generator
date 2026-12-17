import json
from orchestrator import decide_action


def main():
    print("\nORCHESTRATOR TEST")
    print("=" * 40)
    print("Enter a request to test routing (type 'exit' to quit).")

    while True:
        user_request = input("\nYou: ").strip()

        if user_request.lower() in {"exit", "quit", "stop"}:
            print("\nGoodbye!")
            break

        if not user_request:
            print("Please enter a request.")
            continue

        try:
            decision = decide_action(user_request)
            print("\nORCHESTRATOR DECISION:\n")
            print(json.dumps(decision, indent=2))
        except Exception as exc:
            print(f"\nError: {exc}")


if __name__ == "__main__":
    main()
