import openai
from src.config import settings


class HyDEGenerator:

    SYSTEM_PROMPT = (
        "You are a cybersecurity threat intelligence analyst. "
        "Write a 4-sentence excerpt from a threat intelligence report that would directly answer "
        "the following analyst question. Write it as a realistic intelligence document excerpt — "
        "include specific technical details, MITRE technique references, and threat actor mentions "
        "where appropriate. Be concise and factual."
    )

    def __init__(self):
        self.client = openai.OpenAI(api_key=settings.openai_api_key)

    def generate(self, query: str) -> str:
        try:
            response = self.client.chat.completions.create(
                model=settings.openai_model,
                messages=[
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": query},
                ],
                temperature=0.7,
                max_tokens=300,
            )
            result = response.choices[0].message.content.strip()
            print(f"HyDE generated {len(result)} char document for query")
            return result
        except Exception as e:
            print(f"HyDE generation failed: {e}. Using original query.")
            return query
