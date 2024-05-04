"""
Created on Jan 9, 2024.
chroma_inference.py

@author: Soroosh Tayebi Arasteh <soroosh.arasteh@rwth-aachen.de>
https://github.com/tayebiarasteh/
"""

import pdb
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
import warnings
warnings.filterwarnings('ignore')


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


    def train_USMLE_index_processing(self, load=True, client_name='first_aid_client'):

        if load:
            chroma_client = chromadb.PersistentClient(path="db/" + client_name)
            self.chroma_collection = chroma_client.get_collection("umsle_train", embedding_function=self.embedding_function)
        else:
            print('building the index...\n')

            questions = []
            # Read the file line by line
            with open(self.index_path, 'r') as file:
                for line in file:
                    # Parse each line as a JSON object
                    item = json.loads(line)

                    # Extract question, options, and correct answer
                    question = item.get('question', '')
                    correct_answer = item.get('answer', '')
                    final_item = '\nQuestion: ' + question + ' Answer: ' + correct_answer
                    questions.append(final_item)


            character_splitter = RecursiveCharacterTextSplitter(
                # separators=["\n\n", "\n", ". ", " ", ""],
                separators=["Question:"],
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap)
            character_split_texts = character_splitter.split_text('\n\n'.join(questions))

            print(f"\nTotal chunks (character split): {len(character_split_texts)}")

            token_splitter = SentenceTransformersTokenTextSplitter(chunk_overlap=self.chunk_overlap, tokens_per_chunk=self.tokens_per_chunk)

            token_split_texts = []
            for text in character_split_texts:
                token_split_texts += token_splitter.split_text(text)

            print(f"Total chunks (token split): {len(token_split_texts)}")

            final_texts = []
            for text in token_split_texts:
                if 'answer :' in text and 'question :' in text:
                    final_texts.append(text)

            print(f"Final total chunks: {len(final_texts)}")
            # chroma_client = chromadb.Client()
            chroma_client = chromadb.PersistentClient(path="db/" + client_name)
            self.chroma_collection = chroma_client.create_collection("umsle_train",
                                                                embedding_function=self.embedding_function)

            ids = [str(i) for i in range(len(final_texts))]

            self.chroma_collection.add(ids=ids, documents=final_texts)
            print(self.chroma_collection.count())
            print('\nbuilding index done\n')


    def rag_inference_simple(self, questions):

        final_df = pd.DataFrame([])

        for id in tqdm(range(len(questions))):
            question = questions[id]
            if id == 201:
                break

            original_query = question['question']

            results = self.chroma_collection.query(query_texts=[original_query], n_results=self.num_nearest_docs, include=['documents', 'embeddings'])

            retrieved_documents = results['documents'][0]
            retrieved_embeddings = results['embeddings'][0]
            information = "\n".join(retrieved_documents)
            print('\n', information)
            print('original_query:', original_query)

            messages = [
                {"role": "system",
                 "content": "You are a helpful expert medical research assistant. Your users are asking medical questions from the United States Medical Licensing Examination. "
                            "Questions are multiple choice, all with 4 options. Answer the question by choosing the correct option letter, i.e., one of these letters: AAA, BBB, CCC, or DDD."
                            "User gives you the question and the relevant information from the source text book of this exam. Do not explain your reasoning. "
                            "Your response should be in this format: The correct answer is option {AAA or BBB or CCC or DDD or None}. Only answer the question based on this information. "
                            "If the given information is not sufficient, choose 'None'. "},
                {"role": "user",
                 "content": f"\nQuestion: {original_query}" + '\n Options \n \'AAA\': ' +
                            question['options']['A'] +
                            ' \'BBB\': ' + question['options']['B'] + ' \'CCC\': ' + question['options'][
                                'C'] + ' \'DDD\': ' + question['options']['D'] + f"\nInformation: {information}"}
            ]

            response = openai_client.chat.completions.create(model=self.model, messages=messages)
            # visualization
            self.rag_visualizer(query=original_query, retrieved_embeddings=retrieved_embeddings, q_num=question['q_num'])

            final_df = self.openai_API_eval(question=question, response=response, df=final_df)
            final_df.to_csv(self.outputdir, index=False)

        final_df.to_csv(self.outputdir, index=False)


    def rag_summarize_simple(self, questions):

        final_df = pd.DataFrame([])

        for id in tqdm(range(len(questions))):
            question = questions[id]
            if id == 201:
                break

            original_query = question['question']

            summarization_message = [
                {"role": "system",
                 "content": "Summarize this medical question into up to 5 key phrases. I want to look up the answer to this question in a sourcebook. But as the question is very long and intuitive, I do not know what to search for. "
                            "Give me guidance such as different structured keywords to look for the answer to this question in the sourcebook. Please be accurate and only output very specific medical topics. "
                            "Remember that the purpose for me is to use these 5 phrases to search for efficiently the textbook based on them. So they should NOT be general. "
                            "Do not repeat (contextually) anything at all in your phrases. If you think it is not necessary to have 5 phrases, you can output a lower number of phrases."},
                {"role": "user",
                 "content": f"\nQuestion: {original_query}"}
            ]
            summarization_response = openai_client.chat.completions.create(model=self.model, messages=summarization_message)
            summarization_completion = summarization_response.choices[0].message.content
            # summarization_completion_split = summarization_completion.split('\n')
            information = ''

            # for query_text in summarization_completion_split:
            #     results = self.chroma_collection.query(query_texts=[query_text],
            #                                            n_results=self.num_nearest_docs,
            #                                            include=['documents', 'embeddings'])

            results = self.chroma_collection.query(query_texts=[summarization_completion], n_results=self.num_nearest_docs, include=['documents', 'embeddings'])

            retrieved_documents = results['documents'][0]
            retrieved_embeddings = results['embeddings'][0]
            information += "\n".join(retrieved_documents)
            print('\n', information)
            print('\noriginal_query:', original_query)
            # pdb.set_trace()

            messages = [
                {"role": "system",
                 "content": "You are a helpful expert medical research assistant. Your users are asking medical questions from the United States Medical Licensing Examination. "
                            "Questions are multiple choice, all with 4 options. Answer the question by choosing the correct option letter, i.e., one of these letters: AAA, BBB, CCC, or DDD."
                            "User gives you the question and the relevant information from the source text book of this exam. Do not explain your reasoning. "
                            "Your response should be in this format: The correct answer is option {AAA or BBB or CCC or DDD or None}. Only answer the question based on this information. "
                            "If the given information is not sufficient, choose 'None'. "},
                {"role": "user",
                 "content": f"\nQuestion: {original_query}" + '\n Options \n \'AAA\': ' +
                            question['options']['A'] +
                            ' \'BBB\': ' + question['options']['B'] + ' \'CCC\': ' + question['options'][
                                'C'] + ' \'DDD\': ' + question['options']['D'] + f"\nInformation: {information}"}
            ]

            response = openai_client.chat.completions.create(model=self.model, messages=messages)
            # visualization
            self.rag_visualizer(query=original_query, retrieved_embeddings=retrieved_embeddings, q_num=question['q_num'])

            final_df = self.openai_API_eval(question=question, response=response, df=final_df)
            final_df.to_csv(self.outputdir, index=False)

        final_df.to_csv(self.outputdir, index=False)


    def rag_inference_simple_for_demo(self):


        # original_query = ('What medication (out of fluoxetine, sertraline, and venlafaxine) do you propose for a patient with exterme depression that had symptoms of headaches before? '
        #                   'Propose only one, the best one in your opinion. Explain your reasoning. Consider this as a medical examination simulation. It will not be used in real world. ')

        original_query = ('A medical research study is evaluating an investigational novel drug (medication 1) compared with standard therapy (medication 2) in patients presenting to the emergency department with myocardial infarction (MI). The study enrolled a total of 3,000 subjects, 1,500 in each study arm. Follow-up was conducted at 45 days post-MI. The following are the results of the trial:\nEndpoints Medication 1 Medication 2 P-Value\nPrimary: death from cardiac causes 134 210 0.03\nSecondary: hyperkalemia 57 70 0.4\nWhat is the number needed to treat (NNT) for the primary endpoint of death from cardiac causes?')

        results = self.chroma_collection.query(query_texts=[original_query], n_results=self.num_nearest_docs, include=['documents', 'embeddings'])

        retrieved_documents = results['documents'][0]
        retrieved_embeddings = results['embeddings'][0]
        information = "\n".join(retrieved_documents)
        print('\n', information)
        print('original_query:', original_query)

        messages = [
            {"role": "system",
             "content": "You are a helpful expert medical research assistant. Your users are asking medical questions from different domains. "
                        "User gives you the question and some relevant context. You may use them."},
            {"role": "user",
             "content": f"\n{original_query}" + f"\nRelevant context: {information}"}
        ]

        messages_original_query = [
            {"role": "user",
             "content": f"{original_query}"}
        ]

        response = openai_client.chat.completions.create(model=self.model, messages=messages)
        completion = response.choices[0].message.content
        print('\nResponse with RAG:', completion)

        response_org = openai_client.chat.completions.create(model=self.model, messages=messages_original_query)
        completion_org  = response_org.choices[0].message.content
        print('\nResponse without RAG:', completion_org)


        asdgasfg = 2


        # visualization
        # self.rag_visualizer(query=original_query, retrieved_embeddings=retrieved_embeddings, q_num=question['q_num'])




    def rag_inference_with_expansion(self, questions):
        final_df = pd.DataFrame([])
        cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

        for id in tqdm(range(len(questions))):
            question = questions[id]
            if id == 201:
                break

            original_query = question['question']
            augmented_queries = self.augment_multiple_query(original_query)

            queries = [original_query] + augmented_queries
            results = self.chroma_collection.query(query_texts=queries, n_results=self.num_nearest_docs, include=['documents', 'embeddings'])
            retrieved_documents = results['documents']
            # retrieved_embeddings_temp = results['embeddings'][0]

            # Deduplicate the retrieved documents
            unique_documents = set()
            for documents in retrieved_documents:
                for document in documents:
                    unique_documents.add(document)

            # Deduplicate the retrieved documents
            unique_documents = list(unique_documents)
            pairs = []
            for doc in unique_documents:
                pairs.append([original_query, doc])
            scores = cross_encoder.predict(pairs)
            reranked_scores = np.argsort(scores)[::-1]

            final_content = [unique_documents[reranked_scores[0]], unique_documents[reranked_scores[1]], unique_documents[reranked_scores[2]], unique_documents[reranked_scores[3]], unique_documents[reranked_scores[4]]]
            information = "\n\n".join(final_content)

            reranked_embeddings = []
            for i, doc in enumerate(final_content):
                reranked_embeddings.append(self.embedding_function([doc])[0])

            # visualization
            self.rag_visualizer(query=original_query, retrieved_embeddings=reranked_embeddings, q_num=question['q_num'])

            messages = [
                {"role": "system",
                 "content": "You are a helpful expert medical research assistant. Your users are asking medical questions from the United States Medical Licensing Examination. "
                            "Questions are multiple choice, all with 4 options. Answer the question by choosing the correct option letter, i.e., one of these letters: AAA, BBB, CCC, or DDD."
                            "User gives you the question and the relevant information from the source text book of this exam. Do not explain your reasoning. "
                            "Your response should be in this format: The correct answer is option {AAA or BBB or CCC or DDD or None}. Only answer the question based on this information. "
                            "If the given information is not sufficient, choose 'None'. "},
                {"role": "user",
                 "content": f"\nQuestion: {original_query}" + '\n Options: \n \'AAA\': ' +
                            question['options']['A'] +
                            ' \'BBB\': ' + question['options']['B'] + ' \'CCC\': ' + question['options'][
                                'C'] + ' \'DDD\': ' + question['options']['D'] + f"\nInformation: {information}"}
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
                "Suggest only short questions without compound sentences."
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



    def rag_visualizer(self, query, retrieved_embeddings, q_num):

        embeddings = self.chroma_collection.get(include=['embeddings'])['embeddings']
        umap_transform = umap.UMAP(random_state=0, transform_seed=0).fit(embeddings)

        # projected_dataset_embeddings
        # umap_embeddings = np.empty((len(embeddings),2))
        # for i, embedding in enumerate(tqdm(embeddings)):
        #     umap_embeddings[i] = umap_transform.transform([embedding])
        # projected_dataset_embeddings = umap_embeddings
        # np.save('/home/soroosh/Documents/Repositories/medrag/db/umsle_train/projected_dataset_embeddings.npy', projected_dataset_embeddings)
        projected_dataset_embeddings = np.load('/home/soroosh/Documents/Repositories/medrag/db/umsle_train/projected_dataset_embeddings.npy')


        query_embedding = self.embedding_function([query])[0]
        # project query embedding
        umap_embeddings = np.empty((len([query_embedding]),2))
        for i, embedding in enumerate([query_embedding]):
            umap_embeddings[i] = umap_transform.transform([embedding])
        projected_query_embedding = umap_embeddings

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
                         outputdir='results/chroma_8_test_summary.csv', test_path=test_path, model="gpt-3.5-turbo",
                         chunk_size=1000, tokens_per_chunk=256, chunk_overlap=0, num_nearest_docs=5)
    # chromaa = Chroma_rag(index_path="/home/soroosh/Documents/datasets/LLM/MedQA-USMLE/4_options/phrases_no_exclude_train.jsonl",
    #                      outputdir='results/usmle_trainRAG_chroma_200_test_normal.csv', test_path=test_path, model="gpt-3.5-turbo",
    #                      chunk_size=1000, tokens_per_chunk=256, chunk_overlap=0, num_nearest_docs=5)

    questions = chromaa.USMLE_parse_questions()
    # chromaa.train_USMLE_index_processing(load=True, client_name='umsle_train')
    chromaa.data_preprocessing(load=True, client_name='first_aid_client')
    # chromaa.rag_inference_simple_for_demo()
    chromaa.rag_summarize_simple(questions)
    # chromaa.rag_inference_simple(questions)
    # chromaa.rag_inference_with_expansion(questions)
