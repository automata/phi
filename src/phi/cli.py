from .llm import (
    APP_NAME,
    APP_VERSION,
    MODEL,
    SYSTEM_PROMPT,
    _empty_usage,
    _provider_for_model,
    _provider_model_id,
    run_prompt,
    tools,
    update_provider_prices,
)


def app() -> None:
    """Run the interactive phi CLI."""
    yellow = "\033[93m"
    reset = "\033[0m"
    print(f"{yellow}{APP_NAME}{reset} v{APP_VERSION}. type 'exit' to quit.\n")

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    usage_totals = _empty_usage()

    provider = _provider_for_model(MODEL)
    model_id = _provider_model_id(MODEL, provider)
    input_price, output_price = update_provider_prices(MODEL)
    print(f"provider: {provider}, model: {model_id}")
    print(f"pricing: input=${input_price:.6f}/1M, output=${output_price:.6f}/1M\n")

    while True:
        try:
            user_text = input(f"{yellow}φ{reset} ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            break
        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit"}:
            print("bye")
            break
        messages = run_prompt(user_text, MODEL, tools, messages, usage_totals)


if __name__ == "__main__":
    app()
