# llm/llm_agent.py
import os
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("efgh5678efgh5678efgh5678efgh5678efgh5678")  # put your key in .env if you want real LLM replies

def generate_summary(prompt: str, max_tokens: int = 200, temperature: float = 0.2) -> str:
    """
    Generate a concise, actionable summary given a prompt.
    If OPENAI_API_KEY is present and openai package is installed, call OpenAI completion.
    Otherwise return a deterministic fallback summary based on the prompt content.
    """
    if OPENAI_API_KEY:
        try:
            import openai
            openai.api_key = OPENAI_API_KEY
            # Use a completion endpoint for simplicity and portability
            resp = openai.Completion.create(
                engine="text-davinci-003",
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                n=1,
                stop=None
            )
            if resp and getattr(resp, "choices", None):
                text = resp.choices[0].text.strip()
                return text
            return fallback_summary(prompt)
        except Exception as e:
            # in case of any API error, return fallback with error note
            return f"[LLM API error: {e}]\n\n" + fallback_summary(prompt)
    else:
        return fallback_summary(prompt)


def fallback_summary(prompt: str) -> str:
    """
    A deterministic, template-based fallback summary so the app always returns something useful.
    This avoids hard failure when no API key is available.
    """
    # Simple heuristics to make output slightly relevant
    lower = prompt.lower()
    bullets = []
    if "var" in lower or "value-at-risk" in lower:
        bullets.append("- VaR (95%) appears within historical range; review recent volatility spikes.")
    if "forecast" in lower or "predict" in lower:
        bullets.append("- Short-term forecasts indicate mean reversion; consider hedging if exposure is large.")
    if "exposure" in lower or "pnl" in lower:
        bullets.append("- Current exposure requires monitoring; run scenario shocks for 5-10% moves.")
    if not bullets:
        bullets = [
            "- Recent price movement suggests moderate volatility.",
            "- Forecasts are mixed; validate with additional models (e.g., ARIMA/GARCH).",
            "- Check VaR and re-evaluate hedge ratios if drawdown risk increases."
        ]
    return "\n".join(bullets)
