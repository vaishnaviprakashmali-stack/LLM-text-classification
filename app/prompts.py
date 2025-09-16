from langchain_ollama.chat_models import ChatOllama
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

OLLAMA_MODEL = "llama3.1:8b"

llm = ChatOllama(model=OLLAMA_MODEL)

ZERO_SHOT_PROMPT = """You are a classifier. 
Classify the text into: toxic, spam, safe.
Return ONLY JSON with: "class", "confidence", "explanation".
Text: {text}
"""

FEW_SHOT_PROMPT = """You are a classifier. Use examples:
Text: "You are stupid" -> class: toxic
Text: "Buy now at cheap.example" -> class: spam
Text: "I love this product" -> class: safe

Now classify:
{text}
Return ONLY JSON with: "class", "confidence", "explanation".
"""

zero_chain = LLMChain(llm=llm, prompt=PromptTemplate.from_template(ZERO_SHOT_PROMPT))
few_chain = LLMChain(llm=llm, prompt=PromptTemplate.from_template(FEW_SHOT_PROMPT))
