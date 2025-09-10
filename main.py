from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from flask import Flask, request, jsonify, render_template

template = """
Answer the question below.

Here is the conversation history: {context}

Question: {question}

Answer: 

"""

app = Flask(__name__)

model = OllamaLLM(model="llama3")
promt = ChatPromptTemplate.from_template(template)
chain = promt | model

context = ""

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    global context
    data = request.get_json()
    question = data.get("question", "")
    result = chain.invoke({"context": context, "question": question})
    context += f"User: {question}\nAI: {result}\n"
    return jsonify({"answer": result})

if __name__ == "__main__":
    app.run(debug=True)

