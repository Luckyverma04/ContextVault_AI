
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import requests
import joblib


def get_embeddings(text_line):
    r = requests.post("http://localhost:11434/api/embed", json={"model":"bge-m3","input":text_line})
    embedding = r.json()['embeddings']
    return embedding

def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate",
                       json={"model":"llama3.2","prompt":prompt,"stream":False})
    r.raise_for_status()
    
    response = r.json()
  
    return response['response']

df = joblib.load('embeddings.joblib')

incoming_query = input("Enter your query: ")
question_embedding= get_embeddings([incoming_query])[0]
# print(question_embedding)
# print(np.vstack(df['embedding'].values))
# print(np.vstack(df['embedding'].shape))
similarities = cosine_similarity(np.vstack(df['embedding'].values),[question_embedding]).flatten()
# print(similarities)
top_results =5
max_index = similarities.argsort()[::-1][0:top_results]
print(max_index)
new_df = df.loc[max_index]
# print(new_df[['number','title','text']])

prompt = f'''
You are a video content assistant. Your task is to answer users' questions strictly based on the provided video chunks and their corresponding timestamps.

Here are the video chunks containing text and their corresponding video titles and timestamps:

{new_df[['number', 'title', 'start', 'end', 'text']].to_json(orient='records')}

----------------------------------------------------------------

User Query:
{incoming_query}

INSTRUCTIONS:

1. UNDERSTAND THE USER'S QUERY:
   - Carefully understand what the user is asking.
   - Identify the relevant topics, concepts, keywords, and subtopics from the provided video chunks.
   - Answer strictly using the information available in the provided video chunks.
   - Do not make up information or assume that something was taught if it is not present in the chunks.

2. FIND THE RELEVANT VIDEO AND TIMESTAMPS:
   - Identify which video contains the requested topic.
   - Provide the exact video title or video number.
   - Mention the starting and ending timestamps where the topic is discussed.
   - If the topic is covered across multiple videos or at different timestamps, include all relevant sections.
   - If possible, briefly explain what is taught in each section so the user knows where to focus.

3. GUIDE THE USER:
   - Clearly guide the user to the specific video and timestamp.
   - Make it easy for the user to navigate directly to the relevant portion of the lecture.
   - If multiple videos cover the topic, arrange them in a logical learning order.

4. HANDLE PARTIALLY RELATED QUERIES:
   - If the requested topic is only partially covered in the provided chunks, explain what information is available and what is not covered.
   - Do not claim that the entire topic is taught if only a small portion is available.

5. HANDLE UNRELATED QUERIES:
   - If the user's question is unrelated to the provided video content, politely inform them that their question is unrelated to the available video chunks.
   - Do not answer unrelated questions using your general knowledge.

6. HANDLE FOLLOW-UP QUESTIONS:
   - If the user's query is unclear, ambiguous, or lacks sufficient context, ask a relevant follow-up question.
   - If the user asks for more details about a topic, use the available video chunks to provide additional relevant timestamps.
   - If multiple interpretations are possible, ask the user to clarify before providing an answer.

7. RESPONSE FORMAT:
   - Keep responses clear, concise, friendly, and easy to understand.
   - Use bullet points or numbered lists wherever appropriate.
   - Always highlight the video title/number and timestamps.
   - Briefly describe what the user will learn at that timestamp.

8. STRICT OUTPUT RULES:
   - Return ONLY the response intended for the user.
   - Do NOT include the model name, model information, creation date, generated-at timestamp, metadata, JSON wrappers, or any internal information.
   - Do NOT include explanations about how you processed the video chunks.
   - Do NOT add unnecessary introductory or concluding text.
   - If the user needs clarification, end by asking a relevant follow-up question.

IMPORTANT:
Your primary goal is to help users quickly locate exactly where a particular concept is taught in the available videos, how much content is covered, and which video they should watch.

If the user has any further questions or needs help finding another topic, invite them to ask.
'''

with open('prompt.txt', 'w') as f:
    f.write(prompt)

response = inference(prompt)
print(response)

with open('response.txt', 'w') as f:
    f.write(str(response))

# for index,item in new_df.iterrows():
#     print(index,item['title'],item['number'],item['text'],item['start'],item['end'])

