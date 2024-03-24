"""
Created on March 24, 2024.
online_retrieval.py

@author: Soroosh Tayebi Arasteh <soroosh.arasteh@rwth-aachen.de>
https://github.com/tayebiarasteh/
"""

import pdb
import os
import pandas as pd
from tqdm import tqdm
import json
from pypdf import PdfReader
import openai
from openai import OpenAI
import numpy as np
import matplotlib.pyplot as plt
from langchain.docstore.document import Document

import requests
from bs4 import BeautifulSoup
import webbrowser
import re

from langchain import hub
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.prompts import ChatPromptTemplate



import warnings
warnings.filterwarnings('ignore')


openai.api_key = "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"
os.environ["OPENAI_API_KEY"] = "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"
openai_client = OpenAI()

os.environ['LANGCHAIN_TRACING_V2'] = 'true'
os.environ['LANGCHAIN_ENDPOINT'] = 'https://api.smith.langchain.com'
os.environ['LANGCHAIN_API_KEY'] = 'ls__67e22d5891b34869bbe97e85d09ee34a'



def radiopaedia_url_finder(keywords=['biconvex structure', ' CT']):
    output_links = []

    for search_term in keywords:
        search_term = search_term.replace(" ", "+")

        search_url = "https://radiopaedia.org/search?scope=articles&commit=Search&q=" + search_term

        # Perform the HTTP request to get the search results page
        response = requests.get(search_url)

        # Parse the HTML content of the page
        soup = BeautifulSoup(response.text, 'html.parser')

        article_links = soup.find_all('a', class_='search-result-article', limit=5)

        # Extract and print the href attribute of each link, which contains the URL
        for link in article_links:
            article_url = f"https://radiopaedia.org{link['href']}"
            output_links.append(article_url)


    return output_links




def simplified_radiopaedia_url_finder(search_term='radiology'):
    search_term = search_term.replace(" ", "+")

    output_links = []
    search_url = "https://radiopaedia.org/search?scope=articles&commit=Search&q=" + search_term

    # Perform the HTTP request to get the search results page
    response = requests.get(search_url)

    # Parse the HTML content of the page
    soup = BeautifulSoup(response.text, 'html.parser')

    article_links = soup.find_all('a', class_='search-result-article', limit=10)

    # Extract and print the href attribute of each link, which contains the URL
    for link in article_links:
        article_url = f"https://radiopaedia.org{link['href']}"
        output_links.append(article_url)

    return output_links



def simplified_online_rag(question="What does malignant mean?", llm_name="gpt-3.5-turbo", llm_temperature=0,
               embedding_func=HuggingFaceEmbeddings(), chunk_size=1000, chunk_overlap=200):
    loader = WebBaseLoader(
        web_paths=("https://radiopaedia.org/articles/pneumonia-summary?lang=us",),
        # bs_kwargs=dict(
        #     parse_only=bs4.SoupStrainer(
        #         class_=("post-content", "post-title", "post-header")
        #     )
        # ),
    )

    docs = loader.load()

    newpage_content = re.sub(r'\s*\n+\s*', '\n', docs[0].page_content).strip()

    # replace multiple spaces with a single space in each line
    cleaned_document = re.sub(r'\s{2,}', ' ', newpage_content)

    new_doc = Document(
        page_content=cleaned_document,
        metadata={
            "source": "temp",
            "page": 1})

    # Split
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    splits = text_splitter.split_documents([new_doc, new_doc])
    pdb.set_trace()

    # Embed
    # vectorstore = Chroma.from_documents(documents=splits, embedding=OpenAIEmbeddings())
    vectorstore = Chroma.from_documents(documents=splits, embedding=embedding_func)

    retriever = vectorstore.as_retriever()

    #### RETRIEVAL and GENERATION ####

    # Prompt
    prompt = hub.pull("rlm/rag-prompt")

    # LLM
    llm = ChatOpenAI(model_name=llm_name, temperature=llm_temperature)

    # Post-processing
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # Chain
    rag_chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
    )

    pdb.set_trace()
    # Question
    # rag_chain.invoke("What is Task Decomposition?")
    completion = rag_chain.invoke(question)
    print(completion)


def keyword_extractor(query):
    messages = [
        {
            "role": "system",
            "content": "You are a helpful expert medical research assistant. I have a medical question, particularly in the field of radiology. I want you to summarize the question to extract the keywords from it, in a way to be used in online searches for scientific articles about it. At most, return at most 4 keywords. ONLY return the most representative keywords. The keywords should be scientifically radiological."
            
            "Example question 1 = {A 74 year-old patient presents with progressive shortness of breath over the last years. He is a former mining worker. CT shows calcified pleural plaques. What is the most likely diagnosis?}"
            "Example completion 1 = {progressive shortness of breath, calcified pleural plaques, CT}"
            
            "Example question 2 = {A 9 month-old patient presents with sudden lower abdominal pain, nausea and vomiting. The patient has a recent history of a respiratory infection. Ultrasound shows a target-sign in the right lower quadrant. What is the most likely diagnosis?}"
            "Example completion 2 = {lower abdominal pain, nausea and vomiting, respiratory infection, target-sign}"
            
            "Completion template = {keywords separated by semicolon}"
        },
        {"role": "user", "content": query}
    ]

    response = openai_client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=messages,
    )
    content = response.choices[0].message.content
    content = content.split("\n")

    keywords = content[0].split(";")
    return keywords


def topic_extractor(query):
    messages = [
        {
            "role": "system",
            "content": "You are a helpful expert medical research assistant. I have a medical question, particularly in the field of radiology. Name the topic of this question. Your proposed name should be only one entity, without any signs or symbols. Also, the name should contain up to three words only."

                       "Example question = I’m looking at a non-contrast CT of the head of a patient after trauma. I see a large biconvex structure in the left frontotemporal region. What is the most likely diagnosis? Name one diagnosis for it."
                       "Example answer = epidural hematoma"
        },
        {"role": "user", "content": query}
    ]

    response = openai_client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=messages,
    )
    content = response.choices[0].message.content
    content = content.split("\n")

    return content[0]


def vectorstore_adder(url):
    loader = WebBaseLoader(web_paths=(url,),
    )

    docs = loader.load()
    newpage_content = re.sub(r'\s*\n+\s*', '\n', docs[0].page_content).strip()
    # replace multiple spaces with a single space in each line
    cleaned_document = re.sub(r'\s{2,}', ' ', newpage_content)

    new_doc = Document(
        page_content=cleaned_document,
        metadata={
            "source": url,
            "page": 1})

    return new_doc



def main_rag_single(question="What does malignant mean?", llm_name="gpt-3.5-turbo", llm_temperature=0,
               embedding_func=HuggingFaceEmbeddings(), chunk_size=1000, chunk_overlap=200):

    # keywords = keyword_extractor(query=question)
    # print('keywords:', keywords)
    # keywords = ['biconvex structure', ' left frontotemporal region', ' non-contrast CT', ' head trauma']
    # urls = radiopaedia_url_finder(keywords=keywords)

    topic = topic_extractor(query=question)
    topic = 'Pulmonary Nodule Distributions, Differential Diagnoses'

    # if topic has more than 3 words, cut it
    topic = ' '.join(topic.split()[:3])
    print('topic:', topic)
    pdb.set_trace()

    urls = simplified_radiopaedia_url_finder(search_term=topic)
    print('URLs:', urls)

    full_docs = []
    for url in urls:
        new_doc = vectorstore_adder(url)
        full_docs.append(new_doc)

    # Split
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    splits = text_splitter.split_documents(full_docs)

    print("Creating the vectorstore...")
    # Embed
    # vectorstore = Chroma.from_documents(documents=splits, embedding=OpenAIEmbeddings())
    vectorstore = Chroma.from_documents(documents=splits, embedding=embedding_func)
    print("The vectorstore created!")


    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    retrieved_docs = retriever.get_relevant_documents(question)
    sources = []
    for retrieved_doc in retrieved_docs:
        sources.append(retrieved_doc.metadata['source'])
    sources = list(set(sources))

    #### RETRIEVAL and GENERATION ####

    # Prompt
    # prompt = hub.pull("rlm/rag-prompt")

    # Prompt
    template = """You are a helpful expert medical research assistant.
    Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. 
    Use one sentence only and keep the answer concise.:
    
    Context: {context}

    Question: {question}
    """
    prompt = ChatPromptTemplate.from_template(template)

    # LLM
    llm = ChatOpenAI(model_name=llm_name, temperature=llm_temperature)

    # Post-processing
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # Chain
    rag_chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
    )

    # Question
    completion = rag_chain.invoke(question)
    print("\nAnswer:", completion)
    print(f"sources: {sources}")




def main_rag(csv_path, llm_name="gpt-3.5-turbo", llm_temperature=0,
               embedding_func=HuggingFaceEmbeddings(), chunk_size=1000, chunk_overlap=200):

    df = pd.read_csv(csv_path)
    updated_file_path = 'output_results_radrag.csv'
    questions = df['Question'].tolist()
    q_nums = df['Q-Num'].tolist()

    for idx, question in enumerate(tqdm(questions)):

        topic = topic_extractor(query=question)
        # topic = 'coronary artery disease'
        # print('\ntopic:', topic)
        # if topic has more than 3 words, cut it
        # topic = ' '.join(topic.split()[:3])

        urls = simplified_radiopaedia_url_finder(search_term=topic)
        # print('URLs:', urls)

        full_docs = []
        for url in urls:
            new_doc = vectorstore_adder(url)
            full_docs.append(new_doc)

        # Split
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        splits = text_splitter.split_documents(full_docs)

        print("\nCreating the vectorstore...")
        # Embed
        # vectorstore = Chroma.from_documents(documents=splits, embedding=OpenAIEmbeddings())
        vectorstore = Chroma.from_documents(documents=splits, embedding=embedding_func)
        print("The vectorstore created!")


        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

        retrieved_docs = retriever.get_relevant_documents(question)
        sources = []
        for retrieved_doc in retrieved_docs:
            sources.append(retrieved_doc.metadata['source'])
        sources = list(set(sources))

        #### RETRIEVAL and GENERATION ####

        # Prompt
        # prompt = hub.pull("rlm/rag-prompt")

        # Prompt
        template = """You are a helpful expert medical research assistant.
        Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. 
        Use one sentence only and keep the answer concise.:
        
        Context: {context}
    
        Question: {question}
        """
        prompt = ChatPromptTemplate.from_template(template)

        # LLM
        llm = ChatOpenAI(model_name=llm_name, temperature=llm_temperature)

        # Post-processing
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        # Chain
        rag_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
        )

        # Question
        completion = rag_chain.invoke(question)
        # print("\nAnswer:", completion)
        # print(f"sources: {sources}")

        row_to_update = df[df['Q-Num'] == q_nums[idx]].index
        df.loc[row_to_update, 'RAG GPT-3.5-turbo'] = completion
        df.loc[row_to_update, 'GPT3.5 created topic for RAG'] = topic
        df.loc[row_to_update, 'Sources for RAG'] = ', '.join(sources)
        df.to_csv(updated_file_path, index=False)

    df.to_csv(updated_file_path, index=False)





if __name__ == '__main__':
    question = 'What are possible distributions of pumonary nodules? Name one differential diagnosis for each distribution.'
    # simplified_online_rag(question="What does malignant mean?")
    # radiopaedia_url_finder(keywords=['biconvex structure', ' left frontotemporal region', ' non-contrast CT', ' trauma'])

    # keywords = keyword_extractor(query=q3)
    # pdb.set_trace()
    # print(keywords)
    # main_rag_single(question=question, llm_name="gpt-3.5-turbo", llm_temperature=0,
    #                 embedding_func=HuggingFaceEmbeddings(), chunk_size=1000, chunk_overlap=200)

    main_rag(csv_path='results_radrag.csv', llm_name="gpt-3.5-turbo", llm_temperature=0,
             embedding_func=HuggingFaceEmbeddings(), chunk_size=1000, chunk_overlap=200)