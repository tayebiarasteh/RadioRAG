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
from pypdf import PdfReader
import openai
from openai import OpenAI
import numpy as np
import matplotlib.pyplot as plt
from langchain.docstore.document import Document
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.utils import resample
from scipy.stats import ttest_ind


import requests
from bs4 import BeautifulSoup
import webbrowser
import re
import bs4
from operator import itemgetter
from langchain.llms import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, pipeline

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
from langchain_community.llms import Replicate
from langchain.chains import RetrievalQA
from langchain_community.llms import Ollama



import warnings
warnings.filterwarnings('ignore')


openai.api_key = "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"
os.environ["OPENAI_API_KEY"] = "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"
os.environ["REPLICATE_API_TOKEN"] = "r8_UXTHJtDYvIwxSNE7wMeHq1Udi3B9U9H0A3FDu"
openai_client = OpenAI()


os.environ['LANGCHAIN_TRACING_V2'] = 'true'
os.environ['LANGCHAIN_ENDPOINT'] = 'https://api.smith.langchain.com'
os.environ['LANGCHAIN_API_KEY'] = 'ls__67e22d5891b34869bbe97e85d09ee34a'



def main_rag(csv_path, llm_temperature=0, llm_name="mistral-7b", embedding_func=HuggingFaceEmbeddings(), chunk_size=1000, chunk_overlap=200, max_length=512, top_p=1):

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
        # vectorstore = Chroma.from_documents(documents=splits, embedding=embedding_func)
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
    # updated_file_path = 'output_' + csv_path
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
        # model_name = "meta/meta-llama-3-8b:9a9e68fc8695f5847ce944a5cecf9967fd7c64d0fb8c8af1d5bdcc71f03c5e47"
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



def main_rag_bothllms(csv_path, llm_temperature=0.1, embedding_func=HuggingFaceEmbeddings(), chunk_size=1000, chunk_overlap=200, max_length=512, top_p=1):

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
        # vectorstore = Chroma.from_documents(documents=splits, embedding=embedding_func)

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



def main_rag_fourllms(csv_path, llm_temperature=0.1, embedding_func=HuggingFaceEmbeddings(), chunk_size=1000, chunk_overlap=200, max_length=512, top_p=1):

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
        # vectorstore = Chroma.from_documents(documents=splits, embedding=embedding_func)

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



def main_rag_single(question="What does malignant mean?", llm_name="gpt-3.5-turbo", llm_temperature=0,
               embedding_func=HuggingFaceEmbeddings(), chunk_size=1000, chunk_overlap=200):

    # LLM
    llm = Replicate(
        model="mistralai/mixtral-8x7b-instruct-v0.1:5d78bcd7a992c4b793465bcdcf551dc2ab9668d12bb7aa714557a21c1e77041c",
        model_kwargs={"temperature": 0.1, "max_length": 512, "top_p": 1},
    )
    # image_output = llm(question)
    # print(image_output)
    # pdb.set_trace()

    keywords = keyword_extractor(query=question)
    # keywords = ['hyperintense T2', ' hypointense T1', ' arterial enhancement', ' venous washout', ' central scar']
    # keywords = ['{contrast agent', ' percutaneous transhepatic biliary drainage', ' portal vein branches', ' contrast enhancement', ' biliary entry}']
    # keywords = ['{densely sclerotic endplates', ' sagittal X-ray', ' spine', ' 14 year old', ' diagnosis}']
    # keywords = ['IVC opacification', ' renal veins', ' abdominal CT', ' early contrast phase', ' mixed opacified blood', ' unopacified blood']
    # keywords = ['{synovial mass', ' knee MRI', ' T1 hyperintense', ' T2 hyperintense', ' joint effusion}']
    print('keywords:', keywords)

    keywords = keywords[:5]
    urls = radiopaedia_url_finder(keywords=keywords)

    # urls = ['https://radiopaedia.org/articles/rugger-jersey-spine-hyperparathyroidism-1', 'https://radiopaedia.org/articles/reverse-rugger-jersey-spine']
    print('URLs:', urls)

    print("Creating the vectorstore...")
    full_docs = []
    for url in tqdm(urls):
        new_doc = vectorstore_adder(url)
        full_docs.append(new_doc)

    # Split
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    splits = text_splitter.split_documents(full_docs)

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
    # template = """You are a helpful expert medical research assistant.
    # Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know.
    # Use one sentence only and keep the answer concise.:"""
    #
    # # Question: """
    # template += retrieved_docs[0].page_content
    # # template = template + '\n'+ retrieved_docs[1].page_content
    # # template = template + '\n'+ retrieved_docs[2].page_content
    # template += '\n\n  Question: '
    #
    # completion = llm(template + question)
    # print("\nAnswer:", completion)
    # print(f"sources: {sources}")
    # pdb.set_trace()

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
    print(f"sources: {sources}")



def main_single_noRAG(question="What does malignant mean?"):

    # Prompt
    template = """You are a helpful expert medical research assistant. Answer the following question. Use one sentence only and keep the answer concise.:

    Question: """
    prompt = template + question

    # LLM
    llm = Replicate(
        model="a16z-infra/llama7b-v2-chat:4f0a4744c7295c024a1de15e1a63c880d3da035fa1f49bfd344fe076074c8eea",
        # model="a16z-infra/llama13b-v2-chat:df7690f1994d94e96ad9d568eac121aecf50684a0b0963b25a41cc40061269e5",
        # model="replicate/llama70b-v2-chat:e951f18578850b652510200860fc4ea62b3b16fac280f83ff32282f87bbd2e48",
        model_kwargs={"temperature": 0.1, "max_length": 512, "top_p": 1},
    )
    completion = llm(prompt)
    print("\nAnswer:", completion)







if __name__ == '__main__':
    question = 'I see a lesion in an MRI of the liver that is slightly hyperintense on T2 and hypointense on T1 relative to the surrounding liver parenchyma. The lesion shows heterogenous arterial enhancement and a washout in the venous phase. The lesion shows a central scar on T2w imaging. What is the most likely diagnosis?'

    # llm_name="mistral-7b"
    # llm_name="mixtral-8x7b"

    csv_path = 'RSNA-CCA-QA_temp.csv'
    # csv_path = 'RSNA-CCA-QA.csv'
    # main_rag(csv_path=csv_path, llm_name=llm_name, llm_temperature=0.1, chunk_size=1000, chunk_overlap=200, max_length=512, top_p=1)
    # main_noRAG(csv_path=csv_path, llm_name=llm_name, llm_temperature=0.1, max_length=512, top_p=1)


    llm_name="mistral-7b"
    main_noRAG(csv_path=csv_path, llm_name=llm_name, llm_temperature=0.1, max_length=512, top_p=1)
    llm_name="mixtral-8x7b"
    main_noRAG(csv_path=csv_path, llm_name=llm_name, llm_temperature=0.1, max_length=512, top_p=1)
    main_rag_fourllms(csv_path=csv_path, llm_temperature=0.1, max_length=512, top_p=1)


    # main_rag_bothllms(csv_path=csv_path, llm_temperature=0.1, max_length=512, top_p=1)
