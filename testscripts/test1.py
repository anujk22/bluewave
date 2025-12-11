# test_gemini.py

import os
from dotenv import load_dotenv
from google import genai  # google-genai / Gemini Python SDK [web:13][web:189][web:198]


def main():
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("[ERROR] GEMINI_API_KEY not found in environment or .env file.")
        return

    print("[INFO] Creating Gemini client...")
    try:
        client = genai.Client(api_key=api_key)
    except Exception as e:
        print(f"[ERROR] Failed to create Gemini client: {e}")
        return

    prompt = "Answer in one short sentence: what is 2 + 2?"
    model_name = "gemini-2.5-flash"  # or gemini-2.0-flash depending on your project [web:13][web:198]

    print(f"[INFO] Sending test prompt to {model_name}...")
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
        )
        print("[RESULT] Gemini response:")
        print(response.text)
    except Exception as e:
        print("[ERROR] Gemini generate_content failed.")
        print(e)


if __name__ == "__main__":
    main()
