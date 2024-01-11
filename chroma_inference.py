"""
Created on Jan 9, 2024.
chroma_inference.py

@author: Soroosh Tayebi Arasteh <soroosh.arasteh@rwth-aachen.de>
https://github.com/tayebiarasteh/
"""

import pdb
import warnings
warnings.filterwarnings('ignore')
import os
import pandas as pd
from tqdm import tqdm
import json
from dotenv import load_dotenv, find_dotenv
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter, SentenceTransformersTokenTextSplitter
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
import umap
import openai
from openai import OpenAI
import numpy as np
import matplotlib.pyplot as plt
from sentence_transformers import CrossEncoder


openai.api_key = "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"
os.environ["OPENAI_API_KEY"] = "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"
openai_client = OpenAI()


def parse_questions(file_path):
    questions = []

    # Read the file line by line
    with open(file_path, 'r') as file:
        for line in file:
            # Parse each line as a JSON object
            item = json.loads(line)

            # Extract question, options, and correct answer
            question = item.get('question', '')
            options = item.get('options', {})
            correct_answer = item.get('answer', '')
            correct_answer_idx = item.get('answer_idx', '')
            step_num = item.get('meta_info', '')

            # Construct a dictionary for each question
            question_info = {
                'question': question,
                'options': options,
                'correct_answer': correct_answer,
                'correct_answer_idx': correct_answer_idx,
                'step_num': step_num
            }
            questions.append(question_info)

    return questions



def normal_inference_allq(questions):
    client = OpenAI()
    final_df = pd.DataFrame([])

    for id in tqdm(range(len(questions))):

        question = questions[id]

        completion = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system",
                 "content": "This is a multiple choice question. Choose the correct option letter, i.e., one of these letters: A, B, C, or D."},
                {"role": "user", "content": 'Question: ' + question['question'] + '\n Options \n A: ' + question['options']['A'] +
                 ' B: ' + question['options']['B'] + ' C: ' + question['options']['C'] + ' D: ' + question['options']['D']}
            ]
        )
        ground_truth = question['correct_answer_idx']
        completion = completion.choices[0].message.content

        if 'A:' in completion:
            prediction = 'A'
        elif 'B:' in completion:
            prediction = 'B'
        elif 'C:' in completion:
            prediction = 'C'
        elif 'D:' in completion:
            prediction = 'D'
        else:
            prediction = 'None'

        if prediction == ground_truth:
            assessment = 1
        else:
            assessment = 0

        data = {
            'q_num': [id+1],
            'prediction': [prediction],
            'ground_truth': [ground_truth],
            'assessment': [assessment],
            'completion': [completion]
        }

        # Create a DataFrame using the data
        df = pd.DataFrame(data)
        final_df = pd.concat([final_df, df], ignore_index=True)

        final_df.to_csv('normal_results_test.csv', index=False)

    final_df.to_csv('normal_results_test.csv', index=False)



def rag_inference_simple(questions, outputdir):

    openai_client = OpenAI()

    reader = PdfReader("/home/soroosh/Documents/datasets/LLM/rag-usmle/knowledge/USMLE_First_Aid_Step1/USMLE Step 1 2023.pdf")
    pdf_texts = [p.extract_text().strip() for p in tqdm(reader.pages)]

    # Filter the empty strings
    pdf_texts = [text for text in pdf_texts if text]


    character_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " ", ""],
        chunk_size=1000,
        chunk_overlap=0)
    character_split_texts = character_splitter.split_text('\n\n'.join(pdf_texts))

    print(f"\nTotal chunks: {len(character_split_texts)}")

    token_splitter = SentenceTransformersTokenTextSplitter(chunk_overlap=0, tokens_per_chunk=256)

    token_split_texts = []
    for text in character_split_texts:
        token_split_texts += token_splitter.split_text(text)

    print(f"\nTotal chunks: {len(token_split_texts)}")

    embedding_function = SentenceTransformerEmbeddingFunction()

    chroma_client = chromadb.Client()
    chroma_collection = chroma_client.create_collection("USMLE_First_Aid_Step_1_2023", embedding_function=embedding_function)

    ids = [str(i) for i in range(len(token_split_texts))]

    chroma_collection.add(ids=ids, documents=token_split_texts)
    chroma_collection.count()



    final_df = pd.DataFrame([])
    model = "gpt-3.5-turbo"

    for id in tqdm(range(len(questions))):

        question = questions[id]

        query = ('Question: ' + question['question'] + '\n Options \n \'AAA\': ' + question['options']['A'] +
                 ' \'BBB\': ' + question['options']['B'] + ' \'CCC\': ' + question['options']['C'] + ' \'DDD\': ' + question['options']['D'])
        results = chroma_collection.query(query_texts=[question['question']], n_results=5)
        retrieved_documents = results['documents'][0]
        information = "\n\n".join(retrieved_documents)

        messages = [
            {"role": "system",
                "content": "This is a multiple choice question from UMSLE medical exam. Answer the question by choosing the correct option letter, i.e., one of these letters: AAA, BBB, CCC, or DDD."
                           "You will be shown the question, and the relevant information from the source text book of this exam."},
            {"role": "user", "content": f"Question: {query}. \n Information: {information}"}
        ]

        response = openai_client.chat.completions.create(
            model=model,
            messages=messages)
        completion = response.choices[0].message.content

        ground_truth = question['correct_answer_idx']

        if 'AAA' in completion:
            prediction = 'A'
        elif 'BBB' in completion:
            prediction = 'B'
        elif 'CCC' in completion:
            prediction = 'C'
        elif 'DDD' in completion:
            prediction = 'D'
        else:
            prediction = 'None'

        if prediction == ground_truth:
            assessment = 1
        else:
            assessment = 0

        data = {
            'q_num': [id + 1],
            'USMLE_step': [question['step_num']],
            'prediction': [prediction],
            'ground_truth': [ground_truth],
            'assessment': [assessment],
            'completion': [completion],
            'question': [question['question']],
            'options': [question['options']]
        }
        # Create a DataFrame using the data
        df = pd.DataFrame(data)
        final_df = pd.concat([final_df, df], ignore_index=True)

        final_df.to_csv(outputdir, index=False)

    final_df.to_csv(outputdir, index=False)



def rag_inference_with_expansion(questions, outputdir):

    openai_client = OpenAI()

    reader = PdfReader("/home/soroosh/Documents/datasets/LLM/rag-usmle/knowledge/USMLE_First_Aid_Step1/USMLE Step 1 2023.pdf")
    pdf_texts = [p.extract_text().strip() for p in tqdm(reader.pages)]

    # Filter the empty strings
    pdf_texts = [text for text in pdf_texts if text]


    character_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " ", ""],
        chunk_size=1000,
        chunk_overlap=0)
    character_split_texts = character_splitter.split_text('\n\n'.join(pdf_texts))

    print(f"\nTotal chunks: {len(character_split_texts)}")

    token_splitter = SentenceTransformersTokenTextSplitter(chunk_overlap=0, tokens_per_chunk=256)

    token_split_texts = []
    for text in character_split_texts:
        token_split_texts += token_splitter.split_text(text)

    print(f"\nTotal chunks: {len(token_split_texts)}")

    embedding_function = SentenceTransformerEmbeddingFunction()

    chroma_client = chromadb.Client()
    chroma_collection = chroma_client.create_collection("USMLE_First_Aid_Step_1_2023", embedding_function=embedding_function)

    ids = [str(i) for i in range(len(token_split_texts))]

    chroma_collection.add(ids=ids, documents=token_split_texts)
    chroma_collection.count()



    final_df = pd.DataFrame([])
    model = "gpt-3.5-turbo"
    # cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

    for id in tqdm(range(len(questions))):

        question = questions[id]

        original_query = question['question']
        augmented_queries = augment_multiple_query(original_query)

        queries = [original_query] + augmented_queries
        results = chroma_collection.query(query_texts=queries, n_results=5, include=['documents', 'embeddings'])
        retrieved_documents = results['documents']

        # Deduplicate the retrieved documents
        # unique_documents = set()
        # for documents in retrieved_documents:
        #     for document in documents:
        #         unique_documents.add(document)
        # unique_documents = list(unique_documents)
        #
        # pairs = []
        # # for doc in retrieved_documents:
        # #     pairs.append([original_query, doc])
        # # scores = cross_encoder.predict(pairs)
        # # pdb.set_trace()
        # for doc in unique_documents:
        #     pairs.append([original_query, doc])
        # scores = cross_encoder.predict(pairs)
        # # pdb.set_trace()
        #
        # reranked_scores = np.argsort(scores)[::-1]
        # final_content = unique_documents[reranked_scores[0]]
        # final_content = unique_documents[reranked_scores[0]] + unique_documents[reranked_scores[1]] + unique_documents[reranked_scores[2]] + unique_documents[reranked_scores[3]] + unique_documents[reranked_scores[4]]
                         # + unique_documents[reranked_scores[5]] + unique_documents[reranked_scores[6]] + unique_documents[reranked_scores[7]] + unique_documents[reranked_scores[8]] + unique_documents[reranked_scores[9]]




        final_content = retrieved_documents[0]
        information = "\n\n".join(final_content)

        messages = [
            {"role": "system",
                "content": "This is a multiple choice question from the USMLE medical exam. Answer the question by choosing the correct option letter, i.e., one of these letters: AAA, BBB, CCC, or DDD."
                           "You will be shown the question, and the relevant information from the source text book of this exam."},
            {"role": "user", "content": f"Information: {information}" + f"\nQuestion: {original_query}" + '\n Options \n \'AAA\': ' + question['options']['A'] +
                 ' \'BBB\': ' + question['options']['B'] + ' \'CCC\': ' + question['options']['C'] + ' \'DDD\': ' + question['options']['D']}
        ]

        response = openai_client.chat.completions.create(
            model=model,
            messages=messages)
        completion = response.choices[0].message.content

        ground_truth = question['correct_answer_idx']

        if 'AAA' in completion:
            prediction = 'A'
        elif 'BBB' in completion:
            prediction = 'B'
        elif 'CCC' in completion:
            prediction = 'C'
        elif 'DDD' in completion:
            prediction = 'D'
        else:
            prediction = 'None'

        if prediction == ground_truth:
            assessment = 1
        else:
            assessment = 0

        data = {
            'q_num': [id + 1],
            'USMLE_step': [question['step_num']],
            'prediction': [prediction],
            'ground_truth': [ground_truth],
            'assessment': [assessment],
            'completion': [completion],
            'question': [question['question']],
            'options': [question['options']]
        }
        # Create a DataFrame using the data
        df = pd.DataFrame(data)
        final_df = pd.concat([final_df, df], ignore_index=True)

        final_df.to_csv(outputdir, index=False)

    final_df.to_csv(outputdir, index=False)




def augment_multiple_query(query, model="gpt-3.5-turbo"):
    messages = [
        {
            "role": "system",
            "content": "You are a helpful expert medical research assistant. Your users are asking questions about general medicine. "
            "Suggest up to five additional related questions to help them find the information they need, for the provided question. "
            "Suggest only short questions without compound sentences. Suggest a variety of questions that cover different aspects of the topic."
            "Make sure they are complete questions, and that they are related to the original question."
            "Output one question per line. Do not number the questions."
        },
        {"role": "user", "content": query}
    ]

    response = openai_client.chat.completions.create(
        model=model,
        messages=messages,
    )
    content = response.choices[0].message.content
    content = content.split("\n")
    return content



def rag_visualizer():

    reader = PdfReader("/home/soroosh/Documents/datasets/LLM/rag-usmle/knowledge/USMLE_First_Aid_Step1/USMLE Step 1 2023.pdf")
    pdf_texts = [p.extract_text().strip() for p in tqdm(reader.pages)]

    # Filter the empty strings
    pdf_texts = [text for text in pdf_texts if text]


    character_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " ", ""],
        chunk_size=1000,
        chunk_overlap=0)
    character_split_texts = character_splitter.split_text('\n\n'.join(pdf_texts))

    print(f"\nTotal chunks: {len(character_split_texts)}")

    token_splitter = SentenceTransformersTokenTextSplitter(chunk_overlap=0, tokens_per_chunk=256)

    token_split_texts = []
    for text in character_split_texts:
        token_split_texts += token_splitter.split_text(text)

    print(f"\nTotal chunks: {len(token_split_texts)}")

    embedding_function = SentenceTransformerEmbeddingFunction()

    chroma_client = chromadb.Client()
    chroma_collection = chroma_client.create_collection("USMLE_First_Aid_Step_1_2023", embedding_function=embedding_function)

    ids = [str(i) for i in range(len(token_split_texts))]

    chroma_collection.add(ids=ids, documents=token_split_texts)
    chroma_collection.count()

    embeddings = chroma_collection.get(include=['embeddings'])['embeddings']
    umap_transform = umap.UMAP(random_state=0, transform_seed=0).fit(embeddings)

    projected_dataset_embeddings = project_embeddings(embeddings, umap_transform)

    plt.figure()
    plt.scatter(projected_dataset_embeddings[:, 0], projected_dataset_embeddings[:, 1], s=10)
    plt.gca().set_aspect('equal', 'datalim')
    plt.title('Projected Embeddings')
    plt.axis('off')

    query = "What is the total revenue?"

    results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

    retrieved_documents = results['documents'][0]

    query_embedding = embedding_function([query])[0]
    retrieved_embeddings = results['embeddings'][0]

    projected_query_embedding = project_embeddings([query_embedding], umap_transform)
    projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)

    # Plot the projected query and retrieved documents in the embedding space
    plt.figure()
    plt.scatter(projected_dataset_embeddings[:, 0], projected_dataset_embeddings[:, 1], s=10, color='gray')
    plt.scatter(projected_query_embedding[:, 0], projected_query_embedding[:, 1], s=150, marker='X', color='r')
    plt.scatter(projected_retrieved_embeddings[:, 0], projected_retrieved_embeddings[:, 1], s=100, facecolors='none',
                edgecolors='g')

    plt.gca().set_aspect('equal', 'datalim')
    plt.title(f'{query}')
    plt.axis('off')

    query = "What is the strategy around artificial intelligence (AI) ?"
    results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

    retrieved_documents = results['documents'][0]



def project_embeddings(embeddings, umap_transform):
    umap_embeddings = np.empty((len(embeddings),2))
    for i, embedding in enumerate(tqdm(embeddings)):
        umap_embeddings[i] = umap_transform.transform([embedding])
    return umap_embeddings






if __name__ == '__main__':

    file_path = '/home/soroosh/Documents/datasets/LLM/MedQA-USMLE/4_options/phrases_no_exclude_test.jsonl'
    # file_path = '/home/soroosh/Documents/datasets/LLM/MedQA-USMLE/test_chosen.jsonl'
    questions = parse_questions(file_path)

    # rag_inference_simple(questions=questions, outputdir='results/chroma_test.csv')
    rag_inference_with_expansion(questions=questions, outputdir='results/chroma_expansion_full_test.csv')

    # rag_visualizer()

    # # normal_inference_allq(question)
