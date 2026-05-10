import requests
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib

def create_embedding(text_list):
    embeddings = []
    for text in text_list:
        # Clean the text first
        text = text.strip()
        if not text or len(text) < 5:  # skip empty or near-empty chunks
            print(f"WARNING: Skipping bad chunk: {repr(text)}")
            embeddings.append(None)
            continue

        r = requests.post("http://localhost:11434/api/embeddings", json={
            "model": "bge-m3",
            "prompt": text
        })
        response = r.json()
        if "embedding" not in response:
            print(f"WARNING: Bad response for chunk: {repr(text[:80])}")
            print(f"Response: {response}")
            embeddings.append(None)
            continue
        embeddings.append(response["embedding"])
    return embeddings

def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate", json={
            # "model": "deepseek-r1",
            "model": "llama3.2",
            "prompt": prompt,
            "stream": False
    })
    
    response = r.json()
    return response
    
    

df = joblib.load('embeddings.joblib')

incoming_query = input("Ask a Question: ")
question_embedding = create_embedding([incoming_query])[0] 

similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
# print(similarities)
top_results = 5
max_indx = similarities.argsort()[::-1][0:top_results]
print(max_indx)
new_df = df.loc[max_indx] 
# print(new_df[["title", "number", "text"]])

prompt = f'''I am teaching RAG in Getting Started With Agentic RAG With Detailed Implementation Using LangGraph Course. Here are video chunks containing video title , video number ,start time in seconds , end time in seconds, text at that time: 

{new_df[["title", "number", "text","start","end"]].to_json(orient="records")}
----------------------------------------------------
"{incoming_query}"
User asked this question related to these video chunks, you have to answer in a human way (dont mention the above format, its just for you) where and how much content is taught where (in which video and at what timestamp) and guide the user to go to that particular video. If user asks unrelated question , tell him that you can only answer questions related to the course
'''

with open("prompt.txt", "w") as f:
    f.write(prompt)
    
response = inference(prompt)["response"]
print(response)

with open("response.txt", "w") as f:
    f.write(response)
# for index, item in new_df.iterrows():
#     print(index, item['title'],item['number'],item['text'],item['start'],item['end'])