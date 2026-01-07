from flask import Flask, Response, jsonify, request
from flask_cors import CORS  # 支持跨域
import json
import logging
import tiktoken
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import re

# 初始化 Flask 应用
app = Flask(__name__, static_url_path='/static')
CORS(app)  # 启用跨域支持

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 初始化 OpenAI 客户端
client = OpenAI(
    api_key="JPOmYhfTii06IffAA2A104F74bE34f86BdD9D5F27b33E0C3",  # 从环境变量或配置文件中读取
    base_url="https://llmapi.tongji.edu.cn/v1"
)

# 1. 加载知识库（JSON 数据）
def load_knowledge_base(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data

# 2. 读取 combined_context.txt 并分割成 200 token 的 chunk
def split_into_chunks(text, max_tokens=200):
    # 使用 tiktoken 计算 token
    encoding = tiktoken.get_encoding("cl100k_base")
    tokens = encoding.encode(text)
    
    chunks = []
    for i in range(0, len(tokens), max_tokens):
        chunk_tokens = tokens[i:i + max_tokens]
        chunk_text = encoding.decode(chunk_tokens)
        chunks.append(chunk_text)
    return chunks

# 3. 计算 TF-IDF 向量并找到最相关的 3 个 chunk
def find_most_relevant_chunks(query, chunks, top_k=3):
    # 计算 TF-IDF 向量
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(chunks + [query])
    
    # 计算余弦相似度
    query_vector = tfidf_matrix[-1]
    chunk_vectors = tfidf_matrix[:-1]
    similarities = cosine_similarity(query_vector, chunk_vectors).flatten()
    
    # 找到最相关的 top_k 个 chunk
    top_indices = np.argsort(similarities)[-top_k:][::-1]
    return [chunks[i] for i in top_indices]

# 4. 调用 OpenAI API 生成答案
def generate_answer(prompt):
    chat_completion = client.chat.completions.create(
        model="DeepSeek-R1",  # 替换为你的模型名称
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ]
    )
    return chat_completion.choices[0].message.content

# 5. 移除生成答案中的 "思考" 内容
def remove_think_content(text):
    # 构建正则表达式
    pattern = rf'#### 已深度思考\n```\n(.*?)\n```\n'
    # 使用空字符串替换匹配的内容
    result = re.sub(pattern, '', text, flags=re.DOTALL)
    return result

# 6. RAG 主逻辑
def rag_pipeline(question, knowledge_base):
    # 找到最相关的 3 个 chunk
    relevant_chunks = find_most_relevant_chunks(question, knowledge_base, top_k=3)
    
    # 构建 prompt
    context_prompt = "\n\n".join(relevant_chunks)
    prompt = f"""你是一名知识助手，请根据以下上下文回答问题：
{context_prompt}
问题：{question}
答案："""
    
    # 调用 OpenAI API 生成答案
    generated_answer = remove_think_content(generate_answer(prompt))
    return generated_answer

# 加载知识库和分块数据
knowledge_base = load_knowledge_base("combined_context.json")

@app.route("/")
def index():
    return app.send_static_file("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    try:
        data = request.json
        question = data.get("question", "").strip()
        
        # 输入验证
        if not question:
            logger.warning("问题内容为空")
            return jsonify({"error": "问题内容不能为空"}), 400

        logger.info(f"收到问题: {question}")

        # 使用 RAG 逻辑生成答案
        generated_answer = rag_pipeline(question, knowledge_base)

        # 返回生成的答案
        return jsonify({"answer": generated_answer})

    except Exception as e:
        logger.error(f"发生错误: {str(e)}")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)
