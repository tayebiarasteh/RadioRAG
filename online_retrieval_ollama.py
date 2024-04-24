"""
Created on April 20, 2024.
online_retrieval_ollama.py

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
from langchain.docstore.document import Document
from sklearn.utils import resample


import requests
from bs4 import BeautifulSoup
import webbrowser
import re
import bs4
from operator import itemgetter
from langchain.llms import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, pipeline
from langchain_community.llms import Ollama


from langchain import hub
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.prompts import ChatPromptTemplate
from langchain.load import dumps, loads
from langchain.chains import RetrievalQA



import warnings
warnings.filterwarnings('ignore')


openai.api_key = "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"
os.environ["OPENAI_API_KEY"] = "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"
os.environ["REPLICATE_API_TOKEN"] = "r8_UXTHJtDYvIwxSNE7wMeHq1Udi3B9U9H0A3FDu"
openai_client = OpenAI()


os.environ['LANGCHAIN_TRACING_V2'] = 'true'
os.environ['LANGCHAIN_ENDPOINT'] = 'https://api.smith.langchain.com'
os.environ['LANGCHAIN_API_KEY'] = 'ls__67e22d5891b34869bbe97e85d09ee34a'



def main_rag(csv_path, llm_temperature=0, llm_name="llama3-8b", chunk_size=1000, chunk_overlap=200, top_p=1):

    # LLM
    if llm_name == 'llama3-8b':
        llm = Ollama(model="llama3:8b", temperature=llm_temperature, stop=['<|eot_id|>'], top_p=top_p)

    if llm_name == 'llama3-70b':
        llm = Ollama(model="llama3:70b-instruct", temperature=llm_temperature, stop=['<|eot_id|>'], top_p=top_p)


    df = pd.read_csv(csv_path)
    # updated_file_path = 'output_' + csv_path
    updated_file_path = csv_path
    questions = df['Question'].tolist()
    q_nums = df['Q-Num'].tolist()

    for idx, question in enumerate(tqdm(questions)):
        working_df = df[df['Q-Num'] == q_nums[idx]]
        keywords_str = working_df['Keywords_GPT-3.5-turbo'].values[0]
        keywords = eval(keywords_str)

        if len(keywords) > 5:
            keywords = keywords[:5]
        print(keywords)
        urls = radiopaedia_url_finder(keywords=keywords)
        urls = list(set(urls))
        print(len(urls))

        full_docs = []
        for url in urls:
            new_doc = vectorstore_adder(url)
            full_docs.append(new_doc)

        # Split
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        splits = text_splitter.split_documents(full_docs)
        print(len(splits))

        # print("\nCreating the vectorstore...")
        # Embed
        vectorstore = Chroma.from_documents(documents=splits, embedding=OpenAIEmbeddings())
        # print("The vectorstore created!")

        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

        retrieved_docs = retriever.get_relevant_documents(question)
        sources = []
        for retrieved_doc in retrieved_docs:
            sources.append(retrieved_doc.metadata['source'])
        sources = list(set(sources))

        #### RETRIEVAL and GENERATION ####

        # Prompt
        template = """You are a helpful expert medical research assistant.
        Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. 
        Use one sentence only and keep the answer concise.:

        Context: {context}

        Question: {question}
        """
        prompt = ChatPromptTemplate.from_template(template)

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

        row_to_update = df[df['Q-Num'] == q_nums[idx]].index

        if llm_name == 'llama3-8b':
            df.loc[row_to_update, 'RAG llama3-8b'] = completion
            df.loc[row_to_update, 'Sources RAG llama3-8b'] = ', '.join(sources)

        if llm_name == 'llama3-70b':
            df.loc[row_to_update, 'RAG llama3-70b'] = completion
            df.loc[row_to_update, 'Sources RAG llama3-70b'] = ', '.join(sources)

        df.to_csv(updated_file_path, index=False)

    df.to_csv(updated_file_path, index=False)


def main_noRAG(csv_path, llm_name="llama3-8b", llm_temperature=0.0, top_p=1):

    df = pd.read_csv(csv_path)
    # updated_file_path = 'output_' + csv_path
    updated_file_path = csv_path
    questions = df['Question'].tolist()
    q_nums = df['Q-Num'].tolist()

    # Prompt
    template = """You are a helpful expert medical research assistant. Answer the following question. Use one sentence only and keep the answer concise.:

    Question: """

    # LLM
    if llm_name == 'llama3-8b':
        llm = Ollama(model="llama3:8b", temperature=llm_temperature, stop=['<|eot_id|>'], top_p=top_p)

    if llm_name == 'llama3-70b':
        llm = Ollama(model="llama3:70b-instruct", temperature=llm_temperature, stop=['<|eot_id|>'], top_p=top_p)


    for idx, question in enumerate(tqdm(questions)):
        prompt = template + question
        completion = llm(prompt)
        row_to_update = df[df['Q-Num'] == q_nums[idx]].index

        if llm_name == 'llama3-8b':
            df.loc[row_to_update, 'BASELINE llama3-8b'] = completion

        if llm_name == 'llama3-70b':
            df.loc[row_to_update, 'BASELINE llama3-70b'] = completion

        df.to_csv(updated_file_path, index=False)

    df.to_csv(updated_file_path, index=False)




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
            # temp_response = requests.get(article_url)
            # temp_soup = BeautifulSoup(temp_response.text, 'html.parser')
            # templinks = temp_soup.find_all(class_='incoming-links expandable', limit=5)
            # try:
            #     templinks = templinks[0].find_all('a', limit=3)
            #     for templink in templinks:
            #         temparticle_url = f"https://radiopaedia.org{templink['href']}"
            #         output_links.append(temparticle_url)
            # except:
            #     continue



    # for search_term in keywords:
    #     search_term = search_term.replace(" ", "+")
    #
    #     search_url = "https://radiopaedia.org/search?scope=case&commit=Search&q=" + search_term
    #
    #     # Perform the HTTP request to get the search results page
    #     response = requests.get(search_url)
    #
    #     # Parse the HTML content of the page
    #     soup = BeautifulSoup(response.text, 'html.parser')
    #
    #     article_links = soup.find_all('a', class_='search-result-article', limit=5)
    #
    #     # Extract and print the href attribute of each link, which contains the URL
    #     for link in article_links:
    #         article_url = f"https://radiopaedia.org{link['href']}"
    #         output_links.append(article_url)


    return output_links



def vectorstore_adder(url):

    conttt = ''
    while conttt == '':
        loader = WebBaseLoader(web_paths=(url,),bs_kwargs=dict(parse_only=bs4.SoupStrainer(class_=("body user-generated-content"))),)
        docs = loader.load()
        conttt = docs[0].page_content

    # cleaned_document = ''
    # while cleaned_document == '':
    #     response = requests.get(url)
    #     soup = BeautifulSoup(response.text, 'html.parser')
    #     docs = soup.find_all('div', class_='body user-generated-content')
    #     # cleaned_document = ' '.join([element.get_text(strip=True) for element in docs])
    #     extracted_texts = [element.get_text() for element in docs]
    #     cleaned_document = '\n'.join([text.strip() for text in extracted_texts])

    newpage_content = re.sub(r'\s*\n+\s*', '\n', docs[0].page_content).strip()
    # replace multiple spaces with a single space in each line
    cleaned_document = re.sub(r'\s{2,}', ' ', newpage_content)

    new_doc = Document(
        page_content=cleaned_document,
        metadata={
            "source": url,
            "page": 1})

    return new_doc



def main_rag_bothllms(csv_path, llm_temperature=0.1, chunk_size=1000, chunk_overlap=200, top_p=1):

    df = pd.read_csv(csv_path)
    # updated_file_path = 'output_' + csv_path
    updated_file_path = csv_path
    questions = df['Question'].tolist()
    q_nums = df['Q-Num'].tolist()

    for idx, question in enumerate(tqdm(questions)):
        working_df = df[df['Q-Num'] == q_nums[idx]]
        keywords_str = working_df['Keywords_GPT-3.5-turbo'].values[0]
        keywords = eval(keywords_str)

        if len(keywords) > 5:
            keywords = keywords[:5]
        # print(keywords)
        urls = radiopaedia_url_finder(keywords=keywords)
        urls = list(set(urls))
        print(len(urls))

        full_docs = []
        for url in urls:
            new_doc = vectorstore_adder(url)
            full_docs.append(new_doc)

        # Split
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        splits = text_splitter.split_documents(full_docs)
        print(len(splits))

        vectorstore = Chroma.from_documents(documents=splits, embedding=OpenAIEmbeddings())

        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

        retrieved_docs = retriever.get_relevant_documents(question)
        sources = []
        for retrieved_doc in retrieved_docs:
            sources.append(retrieved_doc.metadata['source'])
        sources = list(set(sources))

        #### RETRIEVAL and GENERATION ####
        # Post-processing
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)
        row_to_update = df[df['Q-Num'] == q_nums[idx]].index

        # Prompt
        template = """You are a helpful expert medical research assistant.
        Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know.
        Use one sentence only and keep the answer concise.:

        Context: {context}

        Question: {question}
        """
        prompt = ChatPromptTemplate.from_template(template)

        llm = Ollama(model="llama3:8b", temperature=llm_temperature, stop=['<|eot_id|>'], top_p=top_p)
        rag_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
        )


        completion = rag_chain.invoke(question)
        df.loc[row_to_update, 'RAG llama3-8b'] = completion
        df.loc[row_to_update, 'Sources RAG llama3-8b'] = ', '.join(sources)


        # Prompt
        template = """You are a helpful expert medical research assistant.
        Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know.
        Use one sentence only and keep the answer concise.:

        Context: {context}

        Question: {question}
        """
        prompt = ChatPromptTemplate.from_template(template)

        llm = Ollama(model="llama3:70b-instruct", temperature=llm_temperature, stop=['<|eot_id|>'], top_p=top_p)
        rag_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
        )
        completion = rag_chain.invoke(question)
        df.loc[row_to_update, 'RAG llama3-70b'] = completion
        df.loc[row_to_update, 'Sources RAG llama3-70b'] = ', '.join(sources)


        df.to_csv(updated_file_path, index=False)

    df.to_csv(updated_file_path, index=False)


def main_rag_llama3_70b(csv_path, llm_temperature=0.1, chunk_size=1000, chunk_overlap=200, top_p=1):

    df = pd.read_csv(csv_path)
    # updated_file_path = 'output_' + csv_path
    updated_file_path = csv_path
    questions = df['Question'].tolist()
    q_nums = df['Q-Num'].tolist()

    for idx, question in enumerate(tqdm(questions)):
        working_df = df[df['Q-Num'] == q_nums[idx]]
        keywords_str = working_df['Keywords_GPT-3.5-turbo'].values[0]
        keywords = eval(keywords_str)

        if len(keywords) > 5:
            keywords = keywords[:5]
        # print(keywords)
        urls = radiopaedia_url_finder(keywords=keywords)
        urls = list(set(urls))
        print(len(urls))

        full_docs = []
        for url in urls:
            new_doc = vectorstore_adder(url)
            full_docs.append(new_doc)

        # Split
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        splits = text_splitter.split_documents(full_docs)
        print(len(splits))

        vectorstore = Chroma.from_documents(documents=splits, embedding=OpenAIEmbeddings())

        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

        retrieved_docs = retriever.get_relevant_documents(question)
        sources = []
        for retrieved_doc in retrieved_docs:
            sources.append(retrieved_doc.metadata['source'])
        sources = list(set(sources))

        #### RETRIEVAL and GENERATION ####
        # Post-processing
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)
        row_to_update = df[df['Q-Num'] == q_nums[idx]].index

        # Prompt
        template = """You are a helpful expert medical research assistant.
        Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know.
        Use one sentence only and keep the answer concise.:

        Context: {context}

        Question: {question}
        """
        prompt = ChatPromptTemplate.from_template(template)

        llm = Ollama(model="llama3:70b-instruct", temperature=llm_temperature, stop=['<|eot_id|>'], top_p=top_p)
        rag_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
        )
        completion = rag_chain.invoke(question)
        df.loc[row_to_update, 'RAG llama3-70b'] = completion
        df.loc[row_to_update, 'Sources RAG llama3-70b'] = ', '.join(sources)

        df.to_csv(updated_file_path, index=False)

    df.to_csv(updated_file_path, index=False)





if __name__ == '__main__':

    # csv_path = 'RadioQA.csv'
    # csv_path = 'RSNA-CCA-QA.csv'
    # main_rag(csv_path=csv_path, llm_name=llm_name, llm_temperature=0.0, chunk_size=1000, chunk_overlap=200, top_p=1)
    # main_noRAG(csv_path=csv_path, llm_name=llm_name, llm_temperature=0.0, top_p=1)


    # main_rag_bothllms(csv_path=csv_path, llm_temperature=0.0, top_p=1)

    csv_path = 'RSNA-CCA-QA_temp.csv'
    # llm_name="llama3-8b"
    # main_noRAG(csv_path=csv_path, llm_name=llm_name, llm_temperature=0.0, top_p=1)
    # llm_name="llama3-70b"
    # main_noRAG(csv_path=csv_path, llm_name=llm_name, llm_temperature=0.0, top_p=1)

    # csv_path = 'RSNA-CCA-QA_Mahshad_v4.csv'
    main_rag_llama3_70b(csv_path=csv_path, llm_temperature=0.0, top_p=1)
