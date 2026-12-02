import requests
import json , os
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib
def get_embeddings(text_line):
    r = requests.post("http://localhost:11434/api/embed", json={"model":"bge-m3","input":text_line})
    embedding = r.json()['embeddings']
    return embedding

jsons = os.listdir("jsons")
# print (jsons)
my_dict = []
chunk_id = 0
for json_file in jsons:
    with open(f"jsons/{json_file}", "r", encoding="utf-8") as f:

        content = json.load(f)
    print(f"creating_embeddings for {json_file}")
    embeddings =get_embeddings([c['text'] for c in content['chunks']])    
    for i,chunk in enumerate(content['chunks']):
        # print(chunk)
        chunk['chunk_id'] = chunk_id
        chunk['embedding'] = embeddings[i]
        chunk_id += 1   
        my_dict.append(chunk)
        # print(chunk)
   
# print(my_dict)

df = pd.DataFrame.from_records(my_dict)
# print(df)
joblib.dump(df, 'embeddings.joblib')
