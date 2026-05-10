import requests
import os
import json
import numpy as np
import pandas as pd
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


jsons = os.listdir("jsons")
my_dicts = []
chunk_id = 0

for json_file in jsons:
    with open(f"jsons/{json_file}") as f:
        content = json.load(f)
    print(f"Creating Embeddings for {json_file}")
    embeddings = create_embedding([c['text'] for c in content['chunks']])
       
    for i, chunk in enumerate(content['chunks']):
        if embeddings[i] is None:          # skip bad chunks
            print(f"Skipping chunk {i} due to bad embedding")
            continue
        chunk['chunk_id'] = chunk_id
        chunk['embedding'] = embeddings[i]
        chunk_id += 1
        my_dicts.append(chunk)

df = pd.DataFrame.from_records(my_dicts)
# Save this dataframe
joblib.dump(df, 'embeddings.joblib')