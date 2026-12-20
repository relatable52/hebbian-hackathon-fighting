"""One opt-in OpenAI consistency check for SO-101 key features. No robot access."""
import http.client
import json
import math
import os

MODEL = "gpt-6.1-terra"
REASONS = ("consistent", "motion", "shape_change", "wrong_direction", "uncertain")
SCHEMA = {
    "type": "object",
    "properties": {
        "finding": {"type": "string", "enum": list(REASONS)},
    },
    "required": ["finding"],
    "additionalProperties": False,
}


def features(view):
    """Allow only finite numerical key geometry to leave the machine."""
    x, y = view["head"]
    values = (x, y, view["angle"], view["width"], view["length"])
    if not all(type(v) in (float, int) and math.isfinite(v) for v in values):
        raise ValueError("Expected numeric detection features.")
    return [round(v, 2) for v in values]


def payload(reference, first, second):
    values = [features(view) for view in (reference, first, second)]
    return {
        "model": MODEL, "store": False, "max_output_tokens": 384,
        "reasoning": {"effort": "xhigh"},
        "instructions": (
            "Review key detection consistency only. Input has a taught reference then two "
            "successive views from a stationary 320x240 wrist. Each row is head x,y pixels, "
            "head-to-tip angle degrees (0 right, positive down), head width and key length "
            "in pixels. A small translation from reference is expected. Check whether the "
            "two current observations plausibly track the same grey key with its head on "
            "the left and blade to the right. Flag motion between these observations, "
            "shape change or wrong direction. Use uncertain if inconclusive. Do not "
            "infer depth, clearance, contact, safety or motor commands."
        ),
        "input": json.dumps(values, allow_nan=False),
        "text": {"format": {"name": "key_consistency", "type": "json_schema",
                            "strict": True, "schema": SCHEMA}},
    }


def parse(result):
    if not isinstance(result, dict) or result.get("status") != "completed":
        raise ValueError("OpenAI review did not complete.")
    messages = [item for item in result.get("output", []) if item.get("type") == "message"]
    if len(messages) != 1 or len(messages[0].get("content", [])) != 1:
        raise ValueError("Expected a single review.")
    part = messages[0]["content"][0]
    if part.get("type") != "output_text":
        raise ValueError("No structured review returned.")
    review = json.loads(part["text"])
    if (not isinstance(review, dict) or set(review) != {"finding"}
            or review["finding"] not in REASONS):
        raise ValueError("Invalid review.")
    return review["finding"]


def require_key():
    credential = os.getenv("OPENAI_API_KEY", "").strip()
    if not credential or any(c.isspace() for c in credential):
        raise ValueError("Configure OPENAI_API_KEY in the project .env before review.")
    return credential


def review(reference, first, second):
    """Perform exactly one request. Errors and non-matches block corrections."""
    credential = require_key()
    body = json.dumps(payload(reference, first, second), allow_nan=False)
    client = http.client.HTTPSConnection("api.openai.com", timeout=10)
    try:
        client.request("POST", "/v1/responses", body=body,
                       headers={"Content-Type": "application/json",
                                "Authorization": "Bearer " + credential})
        response = client.getresponse()
        if response.status != 200:
            raise RuntimeError(f"OpenAI review failed (HTTP {response.status}).")
        finding = parse(json.loads(response.read(65536)))
    except (http.client.HTTPException, OSError, ValueError, KeyError, TypeError, AttributeError):
        raise RuntimeError("Unavailable or invalid OpenAI review. No automatic retry.") from None
    finally:
        client.close()
    if finding != "consistent":
        raise RuntimeError(f"OpenAI flagged the key view ({finding}).")
    print("OpenAI key review passed.")


def main():
    """Review three saved feature sets without connecting to RUA."""
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("views", nargs=3, type=Path, metavar="JSON",
                        help="Reference, then two measurements at the same stationary pose")
    parser.add_argument("--send", action="store_true", help="Make one OpenAI request")
    args = parser.parse_args()
    reference, first, second = [json.loads(path.read_text()) for path in args.views]
    for view in (reference, first, second):
        if view["image_size"] != [320, 240] or any(view[k] != reference[k] for k in ("camera", "arm")):
            parser.error("Expected the same 320 x 240 wrist camera and arm.")
        features(view)
    if (math.dist(first["q"], second["q"]) > .004
            or abs(first["jaw"] - second["jaw"]) > .01):
        parser.error("The two wrist measurements do not share the same pose.")
    if not args.send:
        print("Preview only. Feature rows", payload(reference, first, second)["input"])
        return
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
    review(reference, first, second)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from None
