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

import openai
from openai import OpenAI

openai.api_key = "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"
os.environ["OPENAI_API_KEY"] = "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"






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





if __name__ == '__main__':

    # file_path = '/home/soroosh/Documents/datasets/LLM/MedQA-USMLE/4_options/phrases_no_exclude_test.jsonl'
    file_path = '/home/soroosh/Documents/datasets/LLM/MedQA-USMLE/test_chosen.jsonl'
    questions = parse_questions(file_path)

    rag_inference_simple(questions=questions, outputdir='results/chroma_test.csv')

    # # normal_inference_allq(question)
