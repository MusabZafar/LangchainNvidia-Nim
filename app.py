import argparse
import os
import sys
from dotenv import load_dotenv
from openai import OpenAI

DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
DEFAULT_PROMPT = "Provide me a concise article on Machine Learning."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream responses from NVIDIA NIM using the OpenAI-compatible API."
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        default=DEFAULT_PROMPT,
        help="Prompt to send to the model.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"NVIDIA NIM model identifier (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.5,
        help="Sampling temperature (default: 0.5).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="Maximum tokens to generate (default: 1024).",
    )
    return parser.parse_args()


def main() -> int:
    load_dotenv()
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        print(
            "Error: NVIDIA_API_KEY not found. Add it to your .env file or environment.",
            file=sys.stderr,
        )
        return 1

    args = parse_args()
    client = OpenAI(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key=api_key,
    )

    try:
        completion = client.chat.completions.create(
            model=args.model,
            messages=[{"role": "user", "content": args.prompt}],
            temperature=args.temperature,
            top_p=1,
            max_tokens=args.max_tokens,
            stream=True,
        )

        for chunk in completion:
            if chunk.choices and chunk.choices[0].delta.content is not None:
                print(chunk.choices[0].delta.content, end="", flush=True)
        print()
        return 0
    except Exception as exc:
        print(f"\nRequest failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
