import os
import pandas as pd
from openai import OpenAI
from ragas.metrics.collections import Faithfulness, AnswerRelevancy
from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv
import instructor

load_dotenv()

groq_key = os.getenv("GROQ_API_KEY")
if not groq_key:
    raise ValueError("Cannot find GROQ_API_KEY! Please check your .env file.")

print("1. Initializing AI Judges...")

# Point OpenAI client at Groq's OpenAI-compatible endpoint to bypass the Ragas provider bug
groq_client = OpenAI(
    api_key=groq_key,
    base_url="https://api.groq.com/openai/v1"
)
evaluator_llm = llm_factory(
    "openai/gpt-oss-120b",
    provider="openai",
    client=groq_client,
    mode=instructor.Mode.MD_JSON,
    max_tokens=8192,
)
evaluator_embeddings = HuggingFaceEmbeddings(model="all-MiniLM-L6-v2")

faithfulness_scorer = Faithfulness(llm=evaluator_llm)
relevancy_scorer = AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings)

print("2. Preparing test data...")
question = "Why does the team need to re-tune CPU requests specifically for the Reactor service?"
answer = (
    "The context explains that the Reactor service is a high-load workload. "
    "Its existing CPU request settings were causing scheduling bottlenecks in the cluster. "
    "By re-tuning (adjusting) the CPU requests for Reactor, the team can alleviate those "
    "bottlenecks and improve the service's ability to be scheduled and run efficiently."
)
contexts = [
    "Resource Optimization and Debugging: Operations frequently involve deep-dive troubleshooting, "
    "such as re-tuning CPU requests for high-load services like Reactor to resolve scheduling "
    "bottlenecks and debugging complex network port mapping issues for outbound database connections to AWS."
]

print("3. Running RAGAS Evaluation (This takes a few seconds)...")
faithfulness_result = faithfulness_scorer.score(
    user_input=question,
    response=answer,
    retrieved_contexts=contexts,
)
relevancy_result = relevancy_scorer.score(
    user_input=question,
    response=answer,
)

report = pd.DataFrame([{
    "question": question,
    "faithfulness": faithfulness_result.value,
    "answer_relevancy": relevancy_result.value,
}])

print("\n--- FINAL RAG REPORT CARD ---")
print(report)