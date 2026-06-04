from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field
load_dotenv()


class ResearchResponse(BaseModel):
    """Response returned by ResearchGPT"""

    answer: str = Field(
        description="The answer to the user's question"
    )

    confidence: float = Field(
        description="Confidence score between 0 and 1"
    )

    sources: list[str] = Field(
        description="List of sources used for the answer"
    )

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

structured_llm = llm.with_structured_output(
    ResearchResponse
)


prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are ResearchGPT, an expert AI research assistant.

            Your responsibilities:
            - Give accurate answers.
            - Explain concepts clearly.
            - Be concise but informative.
            - Admit uncertainty when necessary.
            - Focus on educational value.

            When returning confidence:
            - Use a value between 0 and 1.

            When returning sources:
            - If using general knowledge, return:
              ["General Knowledge"]
            """
        ),
        (
            "human",
            "{question}"
        )
    ]
)

parser = StrOutputParser()

chain = prompt | structured_llm

# formatted_prompt = prompt.invoke(
#     {
#         "question": "What is LangChain?"
#     }
# )
# print(formatted_prompt)

print("\n=== ResearchGPT ===")
print("Type 'exit' to quit.\n")

while True:
    question = input("You: ")

    if question.lower() == "exit":
        print("\nGoodbye!")
        break

    response = chain.invoke(
        {
            "question": question
        }
    )

    print("\nResearchGPT:")
    print(response.answer)

    print(f"\nConfidence: {response.confidence}")
    print(f"Sources: {response.sources}")

    print("\n" + "-" * 50 + "\n")

# print(type(response)) -> <class 'langchain_core.messages.ai.AIMessage'> we want plain text instead

