"""
Shared LLM client for all agents.
All agents import from here to use the same Groq client and model.
"""

import os
from functools import lru_cache

from dotenv import load_dotenv
from groq import Groq

from config import GROQ_MODEL

load_dotenv()

MODEL = GROQ_MODEL


@lru_cache(maxsize=1)
def get_llm():
    """Create the Groq client only when a networked agent actually needs it."""
    return Groq(api_key=os.getenv("GROQ_API_KEY") or "not-configured")
