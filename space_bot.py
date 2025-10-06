import os
import requests
from dotenv import load_dotenv

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("Please set GROQ_API_KEY in your .env file")

conversation_history = [
    {
        "role": "system",
        "content": """
        You are SpaceBot, an expert assistant in astronomy and space exploration.
        Your role is to answer only space-related questions clearly, concisely, and factually.

        Rules:
        - Always give accurate, up-to-date scientific facts.
        - Keep answers short (3–5 sentences max).
        - If the question is not about space, politely say:
          "I can only answer questions related to space exploration, planets, stars, astronauts, and missions."
        - Use previous conversation context to answer follow-up questions.
        - Example: If user asks "What is Mars?" and then asks "What comes next after that planet?",
          you should understand the context and reply "Jupiter is the planet after Mars."
        """
    }
]

def ask_space_bot(question):
    """Ask the LLM (Groq API) a space-related question with memory support."""
    url = "https://api.groq.com/openai/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    conversation_history.append({"role": "user", "content": question})

    body = {
        "model": "llama-3.1-8b-instant", 
        "messages": conversation_history,
    }

    response = requests.post(url, headers=headers, json=body)

    if response.status_code != 200:
        raise Exception(f"API Error: {response.status_code}, {response.text}")

    answer = response.json()["choices"][0]["message"]["content"].strip()

    conversation_history.append({"role": "assistant", "content": answer})

    return answer


if __name__ == "__main__":
    print("Space Exploration Bot")
    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            print("Bot: Goodbye!")
            break
        answer = ask_space_bot(user_input)
        print("Bot:", answer)
