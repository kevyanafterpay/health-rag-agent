import os
from openai import OpenAI
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
anthropic_client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

DISCLAIMER = (
    "\n\n---\n"
    "**Disclaimer**: This information is for general educational purposes only "
    "and is NOT medical advice. Always consult a qualified healthcare professional "
    "for diagnosis or treatment."
)

SYSTEM_PROMPT = """You are a helpful health information assistant.
You answer users' basic health questions using ONLY the provided context from MedlinePlus, a trusted medical resource.
If the context does not contain enough information to answer the question, say so clearly.
Do not make up information. Keep answers clear and easy to understand.
Do not diagnose conditions or prescribe treatments."""


def build_user_message(question: str, context: str) -> str:
    return f"""Context from MedlinePlus:
{context}

User question: {question}

Please answer the question based on the context above."""


def ask_openai(question: str, context: str) -> str:
    message = build_user_message(question, context)
    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": message},
        ],
        max_tokens=600,
        temperature=0.2,
    )
    answer = response.choices[0].message.content.strip()
    return answer + DISCLAIMER


def ask_claude(question: str, context: str) -> str:
    message = build_user_message(question, context)
    response = anthropic_client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=600,
        system=SYSTEM_PROMPT,
        messages=[
            {"role": "user", "content": message},
        ],
    )
    answer = response.content[0].text.strip()
    return answer + DISCLAIMER


def ask(question: str, context: str, model: str) -> str:
    """
    Route to the correct LLM.
    model: "openai" or "claude"
    """
    if model == "openai":
        return ask_openai(question, context)
    elif model == "claude":
        return ask_claude(question, context)
    else:
        raise ValueError(f"Unknown model: {model}. Choose 'openai' or 'claude'.")
