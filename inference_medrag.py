"""
Created on Dec 28, 2023.
inference_medrag.py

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



def rag_inference_allq(questions, automerging_index):
    final_df = pd.DataFrame([])

    automerging_retriever = automerging_index.as_retriever(similarity_top_k=12)

    retriever = AutoMergingRetriever(automerging_retriever, automerging_index.storage_context, verbose=True)

    rerank = SentenceTransformerRerank(top_n=6, model="BAAI/bge-reranker-base")

    auto_merging_engine = RetrieverQueryEngine.from_args(retriever, node_postprocessors=[rerank])

    for id in tqdm(range(len(questions))):
        question = questions[id]

        auto_merging_response = auto_merging_engine.query(
            'This is a multiple choice question. Choose the correct option letter, i.e., one of these letters: A, B, C, or D. '
            'In your answer, always mention the letter (A, B, C, or D) of the option that you think is correct. '
            '\n Question: ' + question['question'] + '\n Options \n A: ' + question['options']['A'] +
                 ' B: ' + question['options']['B'] + ' C: ' + question['options']['C'] + ' D: ' + question['options']['D']
        )

        ground_truth = question['correct_answer_idx']
        completion = auto_merging_response.response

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
            'q_num': [id + 1],
            'prediction': [prediction],
            'ground_truth': [ground_truth],
            'assessment': [assessment],
            'completion': [completion]
        }

        # Create a DataFrame using the data
        df = pd.DataFrame(data)
        final_df = pd.concat([final_df, df], ignore_index=True)

        final_df.to_csv('1k_pubmed_results_test.csv', index=False)

    final_df.to_csv('1k_pubmed_results_test.csv', index=False)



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
    llm = OpenAI(model="gpt-3.5-turbo")
    # llm = OpenAI(model="gpt-3.5-turbo", temperature=0.1)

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


def automerging_index_loader(indexdir):
    node_parser = HierarchicalNodeParser.from_defaults(chunk_sizes=[2048, 512, 128])

    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
    llm = OpenAI(model="gpt-3.5-turbo")
    # llm = OpenAI(model="gpt-3.5-turbo", temperature=0.1)

    auto_merging_context = ServiceContext.from_defaults(
        llm=llm,
        embed_model=embed_model,
        node_parser=node_parser)

    automerging_index = load_index_from_storage(
        StorageContext.from_defaults(persist_dir=indexdir),
        service_context=auto_merging_context)

    return automerging_index



def evaluation_metrics(dfpath):
    data = pd.read_csv(dfpath)

    predictions = data['prediction']
    ground_truth = data['ground_truth']
    # Calculating accuracy
    accuracy = accuracy_score(ground_truth, predictions)

    # Calculating F1 score (weighted for multi-class)
    f1 = f1_score(ground_truth, predictions, average='macro')
    sensitivity = recall_score(ground_truth, predictions, average='macro')

    try:
        tn, fp, fn, tp = confusion_matrix(ground_truth, predictions)
        specificity = tn / (tn + fp)
    except:
        pass

    print(f"\nAccuracy: {accuracy * 100:.2f}%")
    print(f"macro average F1 Score: {f1 * 100:.2f}%")
    print(f"macro average sensitivity: {sensitivity * 100:.2f}%")
    try:
        print(f"macro average specificity: {specificity.mean() * 100:.2f}%")
    except:
        pass
    print(f'total questions: {len(data)}')




if __name__ == '__main__':

    file_path = '/home/soroosh/Documents/datasets/LLM/MedQA-USMLE/4_options/phrases_no_exclude_test.jsonl'
    questions = parse_questions(file_path)

    # normal_inference_allq(questions)

    # automerging_index = rag_index_builder(docdir="/home/soroosh/Documents/datasets/LLM/PubMed/oa_other/to_test",
    #                   indexdir="/home/soroosh/Documents/datasets/LLM/PubMed/oa_other/index_to_test")

    # automerging_index = automerging_index_loader("/home/soroosh/Documents/datasets/LLM/MedQA-USMLE/4_options/index_train")
    # automerging_index = automerging_index_loader("/home/soroosh/Documents/datasets/LLM/PubMed/oa_other/index_to_test")
    # rag_inference_allq(questions, automerging_index)


    # normal_inference(question)
    # rag_inference(question, automerging_index)

    evaluation_metrics('/home/soroosh/Documents/Repositories/medrag/1k_pubmed_results_test.csv')
    # evaluation_metrics('/home/soroosh/Documents/Repositories/medrag/normal_results_test.csv')
