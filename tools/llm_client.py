# Its job is simple but important: connect your Python application to the LLM through OpenRouter 
# and return a configured LLM object

import os # Python's built-in module for interacting with the operating system

from dotenv import load_dotenv     
from langchain_openai import ChatOpenAI  # It provides an interface for communicating with chat models through an OpenAI-compatible AP
                                         # OpenRouter supports this API format, so we can use ChatOpenAI with its endpoint

load_dotenv() # Its job is to read your .env file and load its variables into the environment
               # load_dotenv() runs when the module is imported, not every time get_llm() is called.


def get_llm():

    api_key = os.getenv("OPENROUTER_API_KEY")  # os.getenv() retrieves an environment variable by its name
    model = os.getenv("OPENROUTER_MODEL")

    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is missing from .env")

    if not model:
        raise ValueError("OPENROUTER_MODEL is missing from .env")

    llm = ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",  # 	Specifies the OpenRouter API endpoint.
        temperature=0                              # We want consistent, focused responses rather than unnecessary creativity
    )

    return llm      # Returns the configured ChatOpenAI object


    # - load_dotenv() puts the variables into the environment.
    # - os.getenv() retrieves those variables from the environment

#     Normally, ChatOpenAI uses an OpenAI API endpoint.
#     But you're using OpenRouter instead

#     base_url="https://openrouter.ai/api/v1":- This tells LangChain to send API requests to OpenRouter rather than the default OpenAI endpoint


# What does temperature mean?

# - Low temperature: More predictable responses.
# - High temperature: More variation and creativity