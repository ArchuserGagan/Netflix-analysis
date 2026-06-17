import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

from recommender import Recommender


# =======================
# Initialization
# =======================

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR.parent / "data" / "Netflix_titles.csv"

if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found:\n{CSV_PATH}"
    )

recommender = Recommender(str(CSV_PATH))


# =======================
# Core Recommendation Function
# =======================

def recommend_movie(liked: str):

    candidates = recommender.get_candidates(liked)

    if candidates is None:
        return "Sorry, I couldn't find that title."

    titles = "\n".join(
        f"- {title}"
        for title in candidates["title"].tolist()
    )

    prompt = f"""
A user liked: {liked}

The recommendation engine found these candidate titles:

{titles}

Choose the 5 best recommendations.

For each recommendation:
1. Show the title.
2. Give one short reason why it is similar.

Keep the response concise and friendly.
"""

    try:

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )

        return response.text

    except Exception as e:
        return f"Gemini Error: {e}"


# =======================
# Interactive Chatbot
# =======================

def start_chatbot():

    print("\n🎬 Netflix Recommendation Chatbot")
    print("Type 'quit' to exit.\n")

    while True:

        liked = input(
            "What movie/show did you like? "
        ).strip()

        if liked.lower() == "quit":
            print("Goodbye! 👋")
            break

        print("\n📺 Recommendations:\n")

        print(recommend_movie(liked))

        print()


# =======================
# Entry Point
# =======================

if __name__ == "__main__":
    start_chatbot()