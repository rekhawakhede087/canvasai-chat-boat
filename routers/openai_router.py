import os
from langchain_openai import ChatOpenAI
from langchain.schema import SystemMessage, HumanMessage, AIMessage


def llm_openai(prompt: str, history: list = None) -> str:
    """
    Calls OpenAI LLM with context-aware conversation.
    
    :param prompt: User input text
    :param history: List of previous messages (optional)
    :return: LLM response string
    """

    llm = ChatOpenAI(
        model="gpt-4o",
        temperature=0.3,     # lower = more accurate, less creative
        api_key=os.getenv("OPENAI_API_KEY")
    )

    # ─────────────────────────────────────────────
    # BUILD MESSAGES (SYSTEM + HISTORY + USER)
    # ─────────────────────────────────────────────
    messages = [
        SystemMessage(
            content=(
                "You are a highly accurate, helpful AI assistant. "
                "Always answer clearly, logically, and with correct information. "
                "Use the conversation context naturally."
            )
        )
    ]

    # Add chat history if provided
    if history:
        for role, text in history:
            if role == "user":
                messages.append(HumanMessage(content=text))
            elif role == "assistant":
                messages.append(AIMessage(content=text))

    # Add the final user message
    messages.append(HumanMessage(content=prompt))

    # ─────────────────────────────────────────────
    # INVOKE THE LLM
    # ─────────────────────────────────────────────
    try:
        response = llm.invoke(messages)
        return response.content

    except Exception as e:
        return f"Error during LLM call: {e}"
