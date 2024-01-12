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




class Chroma_rag:
    def __init__(self, index_path, test_path, outputdir, model="gpt-3.5-turbo",
                 chunk_size=1000, tokens_per_chunk=256, chunk_overlap=0, num_nearest_docs=5):
        self.index_path = index_path
        self.tokens_per_chunk = tokens_per_chunk
        self.chunk_overlap = chunk_overlap
        self.chunk_size = chunk_size
        self.num_nearest_docs = num_nearest_docs
        self.model = model
        self.test_path = test_path
        self.outputdir = outputdir
        self.embedding_function = SentenceTransformerEmbeddingFunction()


    def USMLE_parse_questions(self):
        questions = []
        q_num = 0

        # Read the file line by line
        with open(self.test_path, 'r') as file:
            for line in file:
                # Parse each line as a JSON object
                item = json.loads(line)

                # Extract question, options, and correct answer
                question = item.get('question', '')
                options = item.get('options', {})
                correct_answer = item.get('answer', '')
                correct_answer_idx = item.get('answer_idx', '')
                step_num = item.get('meta_info', '')
                metamap_phrases = item.get('metamap_phrases', '')
                q_num += 1

                # Construct a dictionary for each question
                question_info = {
                    'q_num': q_num,
                    'question': question,
                    'options': options,
                    'correct_answer': correct_answer,
                    'correct_answer_idx': correct_answer_idx,
                    'metamap_phrases': metamap_phrases,
                    'step_num': step_num
                }
                questions.append(question_info)

        return questions


    def data_preprocessing(self, load=True, client_name='first_aid_client'):

        if load:
            chroma_client = chromadb.PersistentClient(path="db/" + client_name)
            self.chroma_collection = chroma_client.get_collection("USMLE_First_Aid_Step_1_2023", embedding_function=self.embedding_function)
        else:
            print('building the index...\n')
            reader = PdfReader(self.index_path)
            pdf_texts = [p.extract_text().strip() for p in tqdm(reader.pages)]

            # Filter the empty strings
            pdf_texts = [text for text in pdf_texts if text]

            character_splitter = RecursiveCharacterTextSplitter(
                separators=["\n\n", "\n", ". ", " ", ""],
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap)
            character_split_texts = character_splitter.split_text('\n\n'.join(pdf_texts))

            print(f"\nTotal chunks (character split): {len(character_split_texts)}")

            token_splitter = SentenceTransformersTokenTextSplitter(chunk_overlap=self.chunk_overlap, tokens_per_chunk=self.tokens_per_chunk)

            token_split_texts = []
            for text in character_split_texts:
                token_split_texts += token_splitter.split_text(text)

            print(f"Total chunks (token split): {len(token_split_texts)}")


            # chroma_client = chromadb.Client()
            chroma_client = chromadb.PersistentClient(path="db/" + client_name)
            self.chroma_collection = chroma_client.create_collection("USMLE_First_Aid_Step_1_2023",
                                                                embedding_function=self.embedding_function)

            ids = [str(i) for i in range(len(token_split_texts))]

            self.chroma_collection.add(ids=ids, documents=token_split_texts)
            self.chroma_collection.count()
            print('\nbuilding index done\n')


    def rag_inference_simple(self, questions):

        final_df = pd.DataFrame([])

        for id in tqdm(range(len(questions))):
            question = questions[id]

            query = question['question']

            results = self.chroma_collection.query(query_texts=[query], n_results=self.num_nearest_docs, include=['documents', 'embeddings'])

            retrieved_documents = results['documents'][0]
            information = "\n".join(retrieved_documents)
            # print('\n', information)

            # visualization
            self.rag_visualizer(query, results, question['q_num'])

            messages = [
                {"role": "system",
                 "content": "You are a helpful expert medical research assistant. Your users are asking medical questions from the United States Medical Licensing Examination. "
                            "Questions are multiple choice, all with 4 options. Answer the question by choosing the correct option letter, i.e., one of these letters: AAA, BBB, CCC, or DDD."
                            "User gives you the question and the relevant information from the source text book of this exam. Do not explain your reasoning. "
                            "Your response should be in this format: The correct answer is option {AAA or BBB or CCC or DDD or None}. Only answer the question based on this information. "
                            "If the given information is not sufficient, choose 'None'. "},
                {"role": "user",
                 "content": f"Information: {information}" + f"\nQuestion: {query}" + '\n Options: \n \'AAA\': ' +
                            question['options']['A'] +
                            ' \'BBB\': ' + question['options']['B'] + ' \'CCC\': ' + question['options'][
                                'C'] + ' \'DDD\': ' + question['options']['D']}
            ]

            response = openai_client.chat.completions.create(model=self.model, messages=messages)
            final_df = self.openai_API_eval(question=question, response=response, df=final_df)
            final_df.to_csv(self.outputdir, index=False)

        final_df.to_csv(self.outputdir, index=False)


    def rag_inference_with_expansion(self, questions):
        final_df = pd.DataFrame([])

        for id in tqdm(range(len(questions))):
            question = questions[id]

            original_query = question['question']
            augmented_queries = self.augment_multiple_query(original_query)

            queries = [original_query] + augmented_queries
            results = self.chroma_collection.query(query_texts=queries, n_results=self.num_nearest_docs, include=['documents', 'embeddings'])
            retrieved_documents = results['documents']

            final_content = retrieved_documents[0]
            information = "\n\n".join(final_content)

            messages = [
                {"role": "system",
                 "content": "You are a helpful expert medical research assistant. Your users are asking medical questions from the United States Medical Licensing Examination. "
                            "Questions are multiple choice, all with 4 options. Answer the question by choosing the correct option letter, i.e., one of these letters: AAA, BBB, CCC, or DDD."
                            "User gives you the question and the relevant information from the source text book of this exam. Do not explain your reasoning. "
                            "Your response should be in this format: The correct answer is option {AAA or BBB or CCC or DDD or None}. Only answer the question based on this information. "
                            "If the given information is not sufficient, choose 'None'. "},
                {"role": "user",
                 "content": f"Information: {information}" + f"\nQuestion: {original_query}" + '\n Options \n \'AAA\': ' +
                            question['options']['A'] +
                            ' \'BBB\': ' + question['options']['B'] + ' \'CCC\': ' + question['options'][
                                'C'] + ' \'DDD\': ' + question['options']['D']}
            ]

            response = openai_client.chat.completions.create(model=self.model, messages=messages)
            final_df = self.openai_API_eval(question=question, response=response, df=final_df)
            final_df.to_csv(self.outputdir, index=False)

        final_df.to_csv(self.outputdir, index=False)


    def openai_API_eval(self, question, response, df):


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
            'q_num': [question['q_num']],
            'USMLE_step': [question['step_num']],
            'prediction': [prediction],
            'ground_truth': [ground_truth],
            'assessment': [assessment],
            'question': [question['question']],
            'options': [question['options']],
            'completion': [completion]
        }
        # Create a DataFrame using the data
        new_df = pd.DataFrame(data)
        output_df = pd.concat([df, new_df], ignore_index=True)

        return output_df


    def augment_multiple_query(self, query):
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
            model=self.model,
            messages=messages,
        )
        content = response.choices[0].message.content
        content = content.split("\n")
        return content



    def rag_visualizer(self, query, results, q_num):

        embeddings = self.chroma_collection.get(include=['embeddings'])['embeddings']
        umap_transform = umap.UMAP(random_state=0, transform_seed=0).fit(embeddings)

        # projected_dataset_embeddings
        # umap_embeddings = np.empty((len(embeddings),2))
        # for i, embedding in enumerate(tqdm(embeddings)):
        #     umap_embeddings[i] = umap_transform.transform([embedding])
        # projected_dataset_embeddings = umap_embeddings
        # np.save('/home/soroosh/Documents/Repositories/medrag/db/first_aid_client/projected_dataset_embeddings.npy', projected_dataset_embeddings)
        projected_dataset_embeddings = np.load('/home/soroosh/Documents/Repositories/medrag/db/first_aid_client/projected_dataset_embeddings.npy')


        query_embedding = self.embedding_function([query])[0]
        # project query embedding
        umap_embeddings = np.empty((len([query_embedding]),2))
        for i, embedding in enumerate([query_embedding]):
            umap_embeddings[i] = umap_transform.transform([embedding])
        projected_query_embedding = umap_embeddings


        retrieved_embeddings = results['embeddings'][0]
        # project embeddings
        umap_embeddings = np.empty((len(retrieved_embeddings),2))
        for i, embedding in enumerate(retrieved_embeddings):
            umap_embeddings[i] = umap_transform.transform([embedding])
        projected_retrieved_embeddings = umap_embeddings

        # Plot the projected query and retrieved documents in the embedding space
        plt.figure()
        plt.scatter(projected_dataset_embeddings[:, 0], projected_dataset_embeddings[:, 1], s=10, color='gray')
        plt.scatter(projected_query_embedding[:, 0], projected_query_embedding[:, 1], s=150, marker='X', color='r')
        plt.scatter(projected_retrieved_embeddings[:, 0], projected_retrieved_embeddings[:, 1], s=100,
                    facecolors='none', edgecolors='g')
        plt.gca().set_aspect('equal', 'datalim')
        plt.title(f'{query}')
        plt.axis('off')
        # plt.show()
        plt.savefig('results/' + str(q_num) + '.png')






if __name__ == '__main__':
    # test_path = '/home/soroosh/Documents/datasets/LLM/MedQA-USMLE/4_options/phrases_no_exclude_test.jsonl'
    test_path = '/home/soroosh/Documents/datasets/LLM/MedQA-USMLE/test_chosen.jsonl'

    chromaa = Chroma_rag(index_path="/home/soroosh/Documents/datasets/LLM/rag-usmle/knowledge/USMLE_First_Aid_Step1/USMLE Step 1 2023.pdf",
                         outputdir='results/chroma_8_test.csv', test_path=test_path, model="gpt-3.5-turbo",
                         chunk_size=1000, tokens_per_chunk=256, chunk_overlap=0, num_nearest_docs=5)
    questions = chromaa.USMLE_parse_questions()
    chromaa.data_preprocessing(load=True, client_name='first_aid_client')
    chromaa.rag_inference_simple(questions)
    # chromaa.rag_inference_with_expansion(questions)
