"""
Created on April 7, 2024.
online_retrieval_replicate.py

@author: Soroosh Tayebi Arasteh <soroosh.arasteh@rwth-aachen.de>
https://github.com/tayebiarasteh/
"""

import pdb
import os
import pandas as pd
from tqdm import tqdm
import json
import openai
from openai import OpenAI
import numpy as np
from langchain.docstore.document import Document


import requests
from bs4 import BeautifulSoup
import re
import bs4

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.prompts import ChatPromptTemplate
from langchain_community.llms import Replicate
from langchain_community.llms import Ollama



import warnings
warnings.filterwarnings('ignore')


openai.api_key = "YOUR_KEY"
os.environ["OPENAI_API_KEY"] = "YOUR_KEY"
os.environ["REPLICATE_API_TOKEN"] = "YOUR_KEY"
openai_client = OpenAI()


os.environ['LANGCHAIN_TRACING_V2'] = 'true'
os.environ['LANGCHAIN_ENDPOINT'] = 'https://api.smith.langchain.com'
os.environ['LANGCHAIN_API_KEY'] = 'YOUR_KEY'



def main_rag(csv_path, llm_temperature=0, llm_name="mistral-7b", embedding_func=OpenAIEmbeddings(), chunk_size=1000, chunk_overlap=200, max_length=512, top_p=1):

    # LLM
    if llm_name == 'mistral-7b':
        model_name = "mistralai/mistral-7b-instruct-v0.2:79052a3adbba8116ebc6697dcba67ad0d58feff23e7aeb2f103fc9aa545f9269"
    if llm_name == 'mixtral-8x7b':
        model_name = "mistralai/mixtral-8x7b-instruct-v0.1:5d78bcd7a992c4b793465bcdcf551dc2ab9668d12bb7aa714557a21c1e77041c"
    if llm_name == 'llama2-7b':
        model_name = "a16z-infra/llama7b-v2-chat:4f0a4744c7295c024a1de15e1a63c880d3da035fa1f49bfd344fe076074c8eea"
    if llm_name == 'llama2-70b':
        model_name = "replicate/llama70b-v2-chat:e951f18578850b652510200860fc4ea62b3b16fac280f83ff32282f87bbd2e48"
    if llm_name == 'llama3-8b':
        model_name = "meta/meta-llama-3-8b-instruct:5a6809ca6288247d06daf6365557e5e429063f32a21146b2a807c682652136b8"
    if llm_name == 'llama3-70b':
        model_name = "meta/meta-llama-3-70b-instruct:fbfb20b472b2f3bdd101412a9f70a0ed4fc0ced78a77ff00970ee7a2383c575d"

    llm = Replicate(
        model=model_name, model_kwargs={"temperature": llm_temperature, "max_length": max_length, "top_p": top_p},
    )

    df = pd.read_csv(csv_path)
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

        vectorstore = Chroma.from_documents(documents=splits, embedding=OpenAIEmbeddings())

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

        if llm_name == 'mistral-7b':
            df.loc[row_to_update, 'RAG mistral-7b-instruct-v0.2'] = completion
            df.loc[row_to_update, 'Sources RAG mistral-7b-instruct-v0.2'] = ', '.join(sources)

        if llm_name == 'mixtral-8x7b':
            df.loc[row_to_update, 'RAG Mixtral-8x7b'] = completion
            df.loc[row_to_update, 'Sources RAG Mixtral-8x7b'] = ', '.join(sources)

        if llm_name == 'llama3-8b':
            df.loc[row_to_update, 'RAG llama3-8b'] = completion
            df.loc[row_to_update, 'Sources RAG llama3-8b'] = ', '.join(sources)

        if llm_name == 'llama3-70b':
            df.loc[row_to_update, 'RAG llama3-70b'] = completion
            df.loc[row_to_update, 'Sources RAG llama3-70b'] = ', '.join(sources)

        df.to_csv(updated_file_path, index=False)

    df.to_csv(updated_file_path, index=False)


def main_noRAG(csv_path, llm_name="mistral-7b", llm_temperature=0.0, max_length=512, top_p=1):

    df = pd.read_csv(csv_path)
    updated_file_path = csv_path
    questions = df['Question'].tolist()
    q_nums = df['Q-Num'].tolist()

    # Prompt
    template = """You are a helpful expert medical research assistant. Answer the following question. Use one sentence only and keep the answer concise.:

    Question: """

    # LLM
    if llm_name == 'mistral-7b':
        model_name = "mistralai/mistral-7b-instruct-v0.2:79052a3adbba8116ebc6697dcba67ad0d58feff23e7aeb2f103fc9aa545f9269"
    if llm_name == 'mixtral-8x7b':
        model_name = "mistralai/mixtral-8x7b-instruct-v0.1:5d78bcd7a992c4b793465bcdcf551dc2ab9668d12bb7aa714557a21c1e77041c"
    if llm_name == 'llama2-7b':
        model_name = "a16z-infra/llama7b-v2-chat:4f0a4744c7295c024a1de15e1a63c880d3da035fa1f49bfd344fe076074c8eea"
    if llm_name == 'llama2-70b':
        model_name = "replicate/llama70b-v2-chat:e951f18578850b652510200860fc4ea62b3b16fac280f83ff32282f87bbd2e48"
    if llm_name == 'llama3-8b':
        model_name = "meta/meta-llama-3-8b-instruct:5a6809ca6288247d06daf6365557e5e429063f32a21146b2a807c682652136b8"
    if llm_name == 'llama3-70b':
        model_name = "meta/meta-llama-3-70b-instruct:fbfb20b472b2f3bdd101412a9f70a0ed4fc0ced78a77ff00970ee7a2383c575d"

    llm = Replicate(
        model=model_name, model_kwargs={"temperature": llm_temperature, "max_length": max_length, "top_p": top_p},
    )

    for idx, question in enumerate(tqdm(questions)):
        prompt = template + question
        completion = llm(prompt)

        row_to_update = df[df['Q-Num'] == q_nums[idx]].index

        if llm_name == 'mistral-7b':
            df.loc[row_to_update, 'BASELINE mistral-7b-instruct-v0.2'] = completion

        if llm_name == 'mixtral-8x7b':
            df.loc[row_to_update, 'BASELINE mixtral-8x7b'] = completion

        if llm_name == 'llama3-8b':
            df.loc[row_to_update, 'BASELINE llama3-8b'] = completion

        if llm_name == 'llama3-70b':
            df.loc[row_to_update, 'BASELINE llama3-70b'] = completion

        df.to_csv(updated_file_path, index=False)

    df.to_csv(updated_file_path, index=False)



def main_rag_bothllms(csv_path, llm_temperature=0.1, embedding_func=OpenAIEmbeddings(), chunk_size=1000, chunk_overlap=200, max_length=512, top_p=1):

    df = pd.read_csv(csv_path)
    updated_file_path = csv_path
    questions = df['Question'].tolist()
    q_nums = df['Q-Num'].tolist()

    for idx, question in enumerate(tqdm(questions)):
        working_df = df[df['Q-Num'] == q_nums[idx]]
        keywords_str = working_df['Keywords_GPT-3.5-turbo'].values[0]
        keywords = eval(keywords_str)

        if len(keywords) > 5:
            keywords = keywords[:5]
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

        llm = Replicate(
            model='mistralai/mistral-7b-instruct-v0.2:79052a3adbba8116ebc6697dcba67ad0d58feff23e7aeb2f103fc9aa545f9269',
            model_kwargs={"temperature": llm_temperature, "max_length": max_length, "top_p": top_p})
        rag_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
        )

        row_to_update = df[df['Q-Num'] == q_nums[idx]].index

        completion = rag_chain.invoke(question)
        df.loc[row_to_update, 'RAG mistral-7b-instruct-v0.2'] = completion
        df.loc[row_to_update, 'Sources RAG mistral-7b-instruct-v0.2'] = ', '.join(sources)


        # Prompt
        template = """You are a helpful expert medical research assistant.
        Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. 
        Use one sentence only and keep the answer concise.:

        Context: {context}

        Question: {question}
        """
        prompt = ChatPromptTemplate.from_template(template)

        llm = Replicate(
            model='mistralai/mixtral-8x7b-instruct-v0.1:5d78bcd7a992c4b793465bcdcf551dc2ab9668d12bb7aa714557a21c1e77041c',
            model_kwargs={"temperature": llm_temperature, "max_length": max_length, "top_p": top_p},)
        rag_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
        )
        completion = rag_chain.invoke(question)
        df.loc[row_to_update, 'RAG Mixtral-8x7b'] = completion
        df.loc[row_to_update, 'Sources RAG Mixtral-8x7b'] = ', '.join(sources)


        df.to_csv(updated_file_path, index=False)

    df.to_csv(updated_file_path, index=False)



def main_rag_fourllms(csv_path, llm_temperature=0.1, embedding_func=OpenAIEmbeddings(), chunk_size=1000, chunk_overlap=200, max_length=512, top_p=1):

    df = pd.read_csv(csv_path)
    updated_file_path = csv_path
    questions = df['Question'].tolist()
    q_nums = df['Q-Num'].tolist()

    for idx, question in enumerate(tqdm(questions)):
        working_df = df[df['Q-Num'] == q_nums[idx]]
        keywords_str = working_df['Keywords_GPT-3.5-turbo'].values[0]
        keywords = eval(keywords_str)

        if len(keywords) > 5:
            keywords = keywords[:5]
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

        ########### LLM 1: Mistral-7B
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

        llm = Replicate(
            model='mistralai/mistral-7b-instruct-v0.2:79052a3adbba8116ebc6697dcba67ad0d58feff23e7aeb2f103fc9aa545f9269',
            model_kwargs={"temperature": llm_temperature, "max_length": max_length, "top_p": top_p})
        rag_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
        )

        row_to_update = df[df['Q-Num'] == q_nums[idx]].index

        completion = rag_chain.invoke(question)
        df.loc[row_to_update, 'RAG mistral-7b-instruct-v0.2'] = completion
        df.loc[row_to_update, 'Sources RAG mistral-7b-instruct-v0.2'] = ', '.join(sources)


        ########### LLM 2: Mixtral 8x7B
        template = """You are a helpful expert medical research assistant.
        Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. 
        Use one sentence only and keep the answer concise.:

        Context: {context}

        Question: {question}
        """
        prompt = ChatPromptTemplate.from_template(template)

        llm = Replicate(
            model='mistralai/mixtral-8x7b-instruct-v0.1:5d78bcd7a992c4b793465bcdcf551dc2ab9668d12bb7aa714557a21c1e77041c',
            model_kwargs={"temperature": llm_temperature, "max_length": max_length, "top_p": top_p},)
        rag_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
        )
        completion = rag_chain.invoke(question)
        df.loc[row_to_update, 'RAG Mixtral-8x7b'] = completion
        df.loc[row_to_update, 'Sources RAG Mixtral-8x7b'] = ', '.join(sources)



        ########### LLM 3: GPT-4
        template = """You are a helpful expert medical research assistant.
        Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. 
        Use one sentence only and keep the answer concise.:

        Context: {context}

        Question: {question}
        """
        prompt = ChatPromptTemplate.from_template(template)

        # LLM
        llm = ChatOpenAI(model_name='gpt-4', temperature=0.0)

        # Chain
        rag_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser())

        # Question
        completion = rag_chain.invoke(question)

        df.loc[row_to_update, 'RAG GPT4'] = completion
        df.loc[row_to_update, 'Sources RAG_GPT4'] = ', '.join(sources)



        ########### LLM 4: Llama3-8B
        template = """You are a helpful expert medical research assistant.
        Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know.
        Use one sentence only and keep the answer concise.:

        Context: {context}

        Question: {question}
        """
        prompt = ChatPromptTemplate.from_template(template)

        llm = Ollama(model="llama3:8b", temperature=0.0, stop=['<|eot_id|>'], top_p=top_p)
        rag_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
        )
        completion = rag_chain.invoke(question)
        df.loc[row_to_update, 'RAG llama3-8b'] = completion
        df.loc[row_to_update, 'Sources RAG llama3-8b'] = ', '.join(sources)

        df.to_csv(updated_file_path, index=False)

    df.to_csv(updated_file_path, index=False)



def radiopaedia_url_finder(keywords=['biconvex structure', ' CT']):
    output_links = []

    for search_term in keywords:
        search_term = search_term.replace(" ", "+")

        search_url = "https://radiopaedia.org/search?scope=articles&commit=Search&q=" + search_term

        response = requests.get(search_url)

        soup = BeautifulSoup(response.text, 'html.parser')

        article_links = soup.find_all('a', class_='search-result-article', limit=5)

        for link in article_links:
            article_url = f"https://radiopaedia.org{link['href']}"
            output_links.append(article_url)

    return output_links



def vectorstore_adder(url):

    conttt = ''
    while conttt == '':
        loader = WebBaseLoader(web_paths=(url,),bs_kwargs=dict(parse_only=bs4.SoupStrainer(class_=("body user-generated-content"))),)
        docs = loader.load()
        conttt = docs[0].page_content

    newpage_content = re.sub(r'\s*\n+\s*', '\n', docs[0].page_content).strip()
    cleaned_document = re.sub(r'\s{2,}', ' ', newpage_content)

    new_doc = Document(
        page_content=cleaned_document,
        metadata={
            "source": url,
            "page": 1})

    return new_doc




