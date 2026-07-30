import asyncio
import os
import google.generativeai as genai
from google.api_core.exceptions import ResourceExhausted

from dotenv import load_dotenv


class ModelGemini:
    def __init__(self):
        load_dotenv()
        self.gemini_api_key = os.getenv("GEMINI_API_KEY")
        if not self.gemini_api_key:
            raise ValueError("API key for GEMINI is not set in the .env file.")
        os.environ["GEMINI_API_KEY"] = self.gemini_api_key
        genai.configure(api_key=self.gemini_api_key)

    async def gemini_response(self, prompt, max_retries=4, retry_wait=30, max_empty_retries=8):
        model = genai.GenerativeModel("gemini-flash-lite-latest")
        attempt = 0
        empty_attempt = 0
        while True:
            try:
                response = model.generate_content(prompt)
                await asyncio.sleep(1)
                return response.text
            except ResourceExhausted:
                attempt += 1
                if attempt >= max_retries:
                    raise
                print(f"Rate limited, waiting {retry_wait}s before retry...")
                await asyncio.sleep(retry_wait)
            except ValueError:
                # Model returned no usable Part (empty response) despite a normal finish_reason.
                # Observed to be a transient per-call glitch, not a quota issue, so it gets its
                # own (larger) retry budget with a short wait rather than sharing max_retries.
                empty_attempt += 1
                if empty_attempt >= max_empty_retries:
                    raise
                print(f"Empty response from model, retrying ({empty_attempt}/{max_empty_retries})...")
                await asyncio.sleep(2)