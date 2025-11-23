import os
from langchain_openai import ChatOpenAI
from langchain.schema import SystemMessage, HumanMessage

def llm_openai(query: str) -> str:
    """
    Calls OpenAI LLM and returns the answer.
    """

    llm = ChatOpenAI(
        model="gpt-4o",
        temperature=0.3,     # accurate answers
        api_key=os.getenv("OPENAI_API_KEY")
    )

    messages = [
        SystemMessage(
            content="You are a highly accurate AI assistant. Answer clearly and correctly."
        ),
        HumanMessage(content=query)
    ]

    response = llm.invoke(messages)
    return response.content



