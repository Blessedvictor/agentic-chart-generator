import os
import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

# Load environment variables from .env
load_dotenv()

# Our initial Gemini model
MODEL_NAME = "gemini-3.8-flash"
MAX_RETRIES = 4
RETRY_DELAY_SECONDS = 5


def _get_api_key() -> str:
    """Retrieve and validate GEMINI_API_KEY from the environment."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY was not found. Check your .env file."
        )
    return api_key


def _generate_content_with_retry(contents, model: str) -> str:
    """Call Gemini with automatic retries on temporary 503/429 server spikes."""
    api_key = _get_api_key()
    last_error = None

    with genai.Client(api_key=api_key) as client:
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=contents,
                )
                return response.text.strip()
            except errors.APIError as exc:
                last_error = exc
                # Retry only transient 503 availability spikes, not daily quota limits (429).
                if getattr(exc, "code", None) != 503 or attempt == MAX_RETRIES:
                    raise
                wait_seconds = RETRY_DELAY_SECONDS * attempt
                print(
                    f"[Gemini temporary {exc.code}] Retrying in {wait_seconds}s "
                    f"(attempt {attempt}/{MAX_RETRIES})..."
                )
                time.sleep(wait_seconds)

    raise last_error


def generate_text(prompt: str, model: str = MODEL_NAME) -> str:
    """
    Send a text prompt to Gemini and return its response.
    """
    return _generate_content_with_retry(contents=prompt, model=model)


def generate_with_image(
    prompt: str,
    image_path: str,
    model: str = MODEL_NAME
) -> str:
    """
    Send a text prompt and image to Gemini.
    Return the model's text response.
    """
    # Locate the image
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Chart image not found: {path.resolve()}"
        )

    # Identify supported image format
    mime_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }
    mime_type = mime_types.get(path.suffix.lower())
    if not mime_type:
        raise ValueError(
            f"Unsupported image format: '{path.suffix}'. "
            f"Supported formats: {sorted(mime_types)}"
        )

    image_part = types.Part.from_bytes(
        data=path.read_bytes(),
        mime_type=mime_type,
    )

    return _generate_content_with_retry(
        contents=[prompt, image_part],
        model=model,
    )
