"""
Created on Jan 2, 2024.
utils_medrag.py

@author: Soroosh Tayebi Arasteh <soroosh.arasteh@rwth-aachen.de>
https://github.com/tayebiarasteh/
"""

import pdb
import warnings
warnings.filterwarnings('ignore')
import os
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, recall_score
import json

import openai
from llama_index import ServiceContext
from llama_index.embeddings import HuggingFaceEmbedding
from llama_index.node_parser import get_leaf_nodes
from llama_index.node_parser import HierarchicalNodeParser
from llama_index import Document
from llama_index import SimpleDirectoryReader
from llama_index.llms import OpenAI
from openai import OpenAI as OpenAIorg
from llama_index import VectorStoreIndex, StorageContext, load_index_from_storage
from llama_index.indices.postprocessor import SentenceTransformerRerank
from llama_index.retrievers import AutoMergingRetriever
from llama_index.query_engine import RetrieverQueryEngine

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




def normal_inference_one(question):
    client = OpenAIorg()

    completion = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system",
             "content": "This is a multiple choice question. Choose the correct option, i.e., A, B, C, or D."},
            {"role": "user", "content": 'Question: ' + question['question'] + '\n Options \n A: ' + question['options']['A'] +
             ' B: ' + question['options']['B'] + ' C: ' + question['options']['C'] + ' D: ' + question['options']['D']}
        ]
    )

    if len(completion.choices[0].message.content) > 1:
        print(completion.choices[0].message.content[0])
    else:
        print(completion.choices[0].message.content)
    print('correct answer:', question['correct_answer_idx'])






def rag_inference(question, automerging_index):
    automerging_retriever = automerging_index.as_retriever(similarity_top_k=12)

    retriever = AutoMergingRetriever(automerging_retriever, automerging_index.storage_context, verbose=True)

    rerank = SentenceTransformerRerank(top_n=6, model="BAAI/bge-reranker-base")

    auto_merging_engine = RetrieverQueryEngine.from_args(retriever, node_postprocessors=[rerank])

    auto_merging_response = auto_merging_engine.query(
        'This is a multiple choice question. Choose the correct option, i.e., one of the options of A, B, C, or D. \n Question: ' + question['question'] + '\n Options \n A: ' + question['options']['A'] +
             ' B: ' + question['options']['B'] + ' C: ' + question['options']['C'] + ' D: ' + question['options']['D']
    )

    if len(auto_merging_response.response) > 1:
        print(auto_merging_response.response[0])
    else:
        print(auto_merging_response.response)
    print('correct answer:', question['correct_answer_idx'])






if __name__ == '__main__':

    # file_path = '/home/soroosh/Documents/datasets/LLM/MedQA-USMLE/4_options/phrases_no_exclude_test.jsonl'
    file_path = '/home/soroosh/Documents/datasets/LLM/MedQA-USMLE/test_chosen.jsonl'
    questions = parse_questions(file_path)

    # automerging_index = rag_index_builder(docdir="/home/soroosh/Documents/datasets/LLM/rag-usmle/knowledge/USMLE_First_Aid_Step1",
    #                   indexdir="/home/soroosh/Documents/datasets/LLM/rag-usmle/knowledge/USMLE_First_Aid_Step1")


    # normal_inference(question)
    # rag_inference(question, automerging_index)

    # evaluation_metrics('/home/soroosh/Documents/Repositories/medrag/FirstAid2023_rag_results_test.csv')
    # evaluation_metrics('/home/soroosh/Documents/Repositories/medrag/normal_results_test.csv')
