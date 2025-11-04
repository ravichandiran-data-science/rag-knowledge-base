# llm.py
import os
from dotenv import load_dotenv
load_dotenv()

USE_MOCK = os.getenv("OPENAI_API_KEY", "") == ""

def generate_answer_with_context(user_question: str, context: str):
    """
    Build a prompt that includes retrieved context and instruction to answer in requested language.
    We will ask the LLM to include short inline citations like [source.pdf#chunk2].
    """
    prompt = f"""
You are an assistant that answers user questions using ONLY the provided sources below.
Provide a concise answer (3-6 sentences) and include explicit citations in square brackets like [filename#chunk_id] when information comes from the sources.
If the answer is not found, say "Information not found in provided documents."

SOURCES:
{context}

QUESTION:
{user_question}

Answer in English and Arabic. Provide English first, then Arabic separated by a line '---'.
"""
    if USE_MOCK:
        # simple mock reply
        return "EN: (mock answer) Please refer to the cited sources.\n---\nAR: (إجابة تجريبية) راجع المصادر المذكورة."
    else:
        import openai
        openai.api_key = os.getenv("OPENAI_API_KEY")
        model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        resp = openai.ChatCompletion.create(
            model=model,
            messages=[
                {"role":"system", "content":"You are a helpful assistant."},
                {"role":"user", "content":prompt}
            ],
            max_tokens=400
        )
        return resp['choices'][0]['message']['content'].strip()
