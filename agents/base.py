"""
Shared LLM client for all agents.
All agents import from here to use the same Groq client and model.
"""

import os
from dotenv import load_dotenv
from groq import Groq
from config import GROQ_MODEL

load_dotenv()

llm = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = GROQ_MODEL
