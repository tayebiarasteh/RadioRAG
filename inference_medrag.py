"""
Created on Dec 28, 2023.
inference_medrag.py

@author: Soroosh Tayebi Arasteh <soroosh.arasteh@rwth-aachen.de>
https://github.com/tayebiarasteh/
"""

import pdb
import os
import warnings
warnings.filterwarnings('ignore')
import os
import openai
import json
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
import pandas as pd
from tqdm import tqdm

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

            # Construct a dictionary for each question
            question_info = {
                'question': question,
                'options': options,
                'correct_answer': correct_answer,
                'correct_answer_idx': correct_answer_idx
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


def normal_inference_allq(questions):
    client = OpenAIorg()
    final_df = pd.DataFrame([])

    for id in tqdm(range(len(questions))):

        question = questions[id]

        completion = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system",
                 "content": "This is a multiple choice question. Choose the correct option letter, i.e., either of these letter: A, B, C, or D."},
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




def automerging_index_loader(indexdir):
    node_parser = HierarchicalNodeParser.from_defaults(chunk_sizes=[2048, 512, 128])

    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
    llm = OpenAI(model="gpt-3.5-turbo", temperature=0.1)

    auto_merging_context = ServiceContext.from_defaults(
        llm=llm,
        embed_model=embed_model,
        node_parser=node_parser)

    automerging_index = load_index_from_storage(
        StorageContext.from_defaults(persist_dir=indexdir),
        service_context=auto_merging_context)

    return automerging_index



def rag_inference(question, automerging_index):
    automerging_retriever = automerging_index.as_retriever(similarity_top_k=12)

    retriever = AutoMergingRetriever(automerging_retriever, automerging_index.storage_context, verbose=True)

    rerank = SentenceTransformerRerank(top_n=6, model="BAAI/bge-reranker-base")

    auto_merging_engine = RetrieverQueryEngine.from_args(retriever, node_postprocessors=[rerank])

    auto_merging_response = auto_merging_engine.query(
        'This is a multiple choice question. Choose the correct option, i.e., A, B, C, or D. \n Question: ' + question['question'] + '\n Options \n A: ' + question['options']['A'] +
             ' B: ' + question['options']['B'] + ' C: ' + question['options']['C'] + ' D: ' + question['options']['D']
    )

    if len(auto_merging_response.response) > 1:
        print(auto_merging_response.response[0])
    else:
        print(auto_merging_response.response)
    print('correct answer:', question['correct_answer_idx'])




def rag_index_builder(docdir="/home/soroosh/Documents/datasets/LLM/MedQA-USMLE/4_options/dev",
                      indexdir="/home/soroosh/Documents/datasets/LLM/MedQA-USMLE/4_options/indexes"):

    documents = SimpleDirectoryReader(docdir).load_data()
    document = Document(text="\n\n".join([doc.text for doc in documents]))

    node_parser = HierarchicalNodeParser.from_defaults(
        chunk_sizes=[2048, 512, 128])

    nodes = node_parser.get_nodes_from_documents([document])

    leaf_nodes = get_leaf_nodes(nodes)
    # nodes_by_id = {node.node_id: node for node in nodes}

    # parent_node = nodes_by_id[leaf_nodes[30].parent_node.node_id]

    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
    llm = OpenAI(model="gpt-3.5-turbo", temperature=0.1)

    auto_merging_context = ServiceContext.from_defaults(
        llm=llm,
        embed_model=embed_model,
        node_parser=node_parser)

    storage_context = StorageContext.from_defaults()
    storage_context.docstore.add_documents(nodes)

    automerging_index = VectorStoreIndex(leaf_nodes, storage_context=storage_context, service_context=auto_merging_context)

    # storing the index
    automerging_index.storage_context.persist(persist_dir=indexdir)

    return automerging_index








if __name__ == '__main__':

    file_path = '/home/soroosh/Documents/datasets/LLM/MedQA-USMLE/4_options/phrases_no_exclude_test.jsonl'
    questions = parse_questions(file_path)
    # questions[0]['question']
    # ask_question(questions[0]['question'])


    # automerging_index = rag_index_builder(docdir="/home/soroosh/Documents/datasets/LLM/MedQA-USMLE/4_options/dev",
    #                   indexdir="/home/soroosh/Documents/datasets/LLM/MedQA-USMLE/4_options/index_dev")
    # question = questions[0]


    normal_inference_allq(questions)
    # normal_inference(question)
    # automerging_index = automerging_index_loader("/home/soroosh/Documents/datasets/LLM/MedQA-USMLE/4_options/index_dev")
    # rag_inference(question, automerging_index)
