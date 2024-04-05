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
import bs4
from operator import itemgetter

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
            "content": "You are a helpful expert medical research assistant. I have a question in the field of radiology. Give me keywords based on it, in a way to be used in online searching for scientific articles about it. Give me up to five sets of representative keywords. The keywords should be scientific and radiological terms."
            
            "Example question 1: I am looking at a prostate MRI and see a lesion in the right posterolateral peripheral zone. The lesion is hypointense in T2 imaging, hyperintense in DWI, hypointense in ADC and has a strong and early signal enhancement after contrast administration. What kind of lesion could this be?"
            "Example completion 1: hypointense T2; hyperintense DWI; hypointense ADC; prostate lesion; right posterolateral peripheral"
            
            "Example question 2: A 9 month-old patient presents with sudden lower abdominal pain, nausea and vomiting. The patient has a recent history of a respiratory infection. Ultrasound shows a target-sign in the right lower quadrant. What is the most likely diagnosis?"
            "Example completion 2: lower abdominal pain; nausea and vomiting; respiratory infection; ultrasound target sign; right lower quadrant"

            "Completion template: {keywords separated by semicolon}"
        },
        {"role": "user", "content": query}
    ]

    response = openai_client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=messages,
        temperature=0
    )
    content = response.choices[0].message.content
    content = content.split("\n")
    keywords = content[0].split(";")
    return keywords


def question_summarizer(query):
    messages = [
        {
            "role": "system",
            "content": "You are a helpful expert medical research assistant. Summarize the given question without losing any important content into a shorter question."
                       "Question = {question}"
        },
        {"role": "user", "content": query}
    ]

    response = openai_client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=messages,
        temperature=0
    )
    content = response.choices[0].message.content
    return content


def vectorstore_adder(url):

    loader = WebBaseLoader(web_paths=(url,),
       bs_kwargs=dict(
           parse_only=bs4.SoupStrainer(
               class_=("body user-generated-content")
           )
       ),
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

    # summarized_question = question_summarizer(question)
    # print('SUMMARIZED QUESTION:', summarized_question)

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
    vectorstore = Chroma.from_documents(documents=splits, embedding=OpenAIEmbeddings())
    # vectorstore = Chroma.from_documents(documents=splits, embedding=embedding_func)
    print("The vectorstore created!")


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


def main_rag_single_fusion(question="What does malignant mean?", llm_name="gpt-3.5-turbo", llm_temperature=0,
               embedding_func=HuggingFaceEmbeddings(), chunk_size=1000, chunk_overlap=200):

    # keywords = keyword_extractor(query=question)
    keywords = ['{contrast agent', ' percutaneous transhepatic biliary drainage', ' portal vein branches', ' contrast enhancement', ' biliary entry}']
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
    vectorstore = Chroma.from_documents(documents=splits, embedding=OpenAIEmbeddings())
    # vectorstore = Chroma.from_documents(documents=splits, embedding=embedding_func)
    print("The vectorstore created!")


    # retriever = vectorstore.as_retriever(search_kwargs={"k": 20})
    # retrieved_docs = retriever.get_relevant_documents(question)
    # pdb.set_trace()

    retriever = vectorstore.as_retriever(search_kwargs={"k": 20})

    # RAG-Fusion
    template = """You are an AI language model assistant. Your task is to generate five
    different versions of the given user question to retrieve relevant documents from a vector
    database. By generating multiple perspectives on the user question, your goal is to help
    the user overcome some of the limitations of the distance-based similarity search.
    Provide these alternative questions separated by newlines. Original question: {question}"""
    prompt_rag_fusion = ChatPromptTemplate.from_template(template)

    generate_queries = (
            prompt_rag_fusion
            | ChatOpenAI(model_name=llm_name, temperature=llm_temperature)
            | StrOutputParser()
            | (lambda x: x.split("\n"))
    )

    retrieval_chain_rag_fusion = generate_queries | retriever.map() | reciprocal_rank_fusion
    retrieved_docs = retrieval_chain_rag_fusion.invoke({"question": question})


    sources = []
    for retrieved_doc in retrieved_docs:
        # sources.append(retrieved_doc.metadata['source'])
        sources.append(retrieved_doc[0].metadata['source'])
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

    # # Chain
    # rag_chain = (
    #         {"context": retriever | format_docs, "question": RunnablePassthrough()}
    #         | prompt
    #         | llm
    #         | StrOutputParser()
    # )

    # Question
    # completion = rag_chain.invoke(question)

    # Fusion
    rag_chain = (
            {"context": retrieval_chain_rag_fusion, "question": itemgetter("question")}
            | prompt
            | llm
            | StrOutputParser()
    )

    # Question
    completion = rag_chain.invoke({"question":question})
    print("\nAnswer:", completion)
    print(f"sources: {sources}")




def main_rag(csv_path, llm_name="gpt-3.5-turbo", llm_temperature=0,
               embedding_func=HuggingFaceEmbeddings(), chunk_size=1000, chunk_overlap=200):

    df = pd.read_csv(csv_path)
    updated_file_path = 'output_results_radrag.csv'
    questions = df['Question'].tolist()
    q_nums = df['Q-Num'].tolist()

    for idx, question in enumerate(tqdm(questions)):
        keywords = keyword_extractor(query=question)
        keywords = keywords[:5]
        # print(keywords)
        urls = radiopaedia_url_finder(keywords=keywords)
        # print(urls)

        full_docs = []
        for url in urls:
            new_doc = vectorstore_adder(url)
            full_docs.append(new_doc)

        # Split
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        splits = text_splitter.split_documents(full_docs)

        print("\nCreating the vectorstore...")
        # Embed
        vectorstore = Chroma.from_documents(documents=splits, embedding=OpenAIEmbeddings())
        # vectorstore = Chroma.from_documents(documents=splits, embedding=embedding_func)
        print("The vectorstore created!")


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
        df.loc[row_to_update, 'RAG answer'] = completion
        df.loc[row_to_update, 'Keywords'] = str(keywords)
        df.loc[row_to_update, 'Sources for RAG'] = ', '.join(sources)
        df.to_csv(updated_file_path, index=False)

    df.to_csv(updated_file_path, index=False)


def reciprocal_rank_fusion(results: list[list], k=60):
    """ Reciprocal_rank_fusion that takes multiple lists of ranked documents
        and an optional parameter k used in the RRF formula """

    # Initialize a dictionary to hold fused scores for each unique document
    fused_scores = {}

    # Iterate through each list of ranked documents
    for docs in results:
        # Iterate through each document in the list, with its rank (position in the list)
        for rank, doc in enumerate(docs):
            # Convert the document to a string format to use as a key (assumes documents can be serialized to JSON)
            doc_str = dumps(doc)
            # If the document is not yet in the fused_scores dictionary, add it with an initial score of 0
            if doc_str not in fused_scores:
                fused_scores[doc_str] = 0
            # Retrieve the current score of the document, if any
            previous_score = fused_scores[doc_str]
            # Update the score of the document using the RRF formula: 1 / (rank + k)
            fused_scores[doc_str] += 1 / (rank + k)

    # Sort the documents based on their fused scores in descending order to get the final reranked results
    reranked_results = [
        (loads(doc), score)
        for doc, score in sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
    ]

    # Return the reranked results as a list of tuples, each containing the document and its fused score
    return reranked_results







if __name__ == '__main__':
    # question = 'I see a lesion in an MRI of the liver that is slightly hyperintense on T2 and hypointense on T1 relative to the surrounding liver parenchyma. The lesion shows heterogenous arterial enhancement and a washout in the venous phase. The lesion shows a central scar on T2w imaging. What is the most likely diagnosis?'
    # question = 'I see prominent endplate densities at multiple contiguous vertebral levels on a sagittal X-ray of the spine and a well-defined lesion of the sixth rib on a chest X-ray. What is the most likely underlying condition?'
    # question = 'After application of contrast agent into a percutaneous transhepatic biliary drainage, portal vein branches distal to the biliary entry of the drainage show contrast enhancement. What is the most likely diagnosis?'
    # question = 'I see densily sclerotic endplates in a sagittal X-ray of the spine of a 14 year old patient. What is the most likely diagnosis?'
    question = 'I see mixed opacified and unopacified blood in the IVC at and cranial of the renal veins after on a abdominal CT scan at an early contrast phase after i.v. contrast application. The infrarenal vena cava appears mostly unopacified. What is the most likely diagnosis?'
    # question = 'I see a synovial mass on a knee MRI. The mass is T1 and T2 hyperintense. There is a concomitant joint effusion. What is the most likely diagnosis?'
    # simplified_online_rag(question="What does malignant mean?")
    # radiopaedia_url_finder(keywords=['biconvex structure', ' left frontotemporal region', ' non-contrast CT', ' trauma'])

    # keywords = keyword_extractor(query=q3)
    # pdb.set_trace()
    # print(keywords)
    # main_rag_single(question=question, llm_name="gpt-3.5-turbo", llm_temperature=0,
    #                 embedding_func=HuggingFaceEmbeddings(), chunk_size=1000, chunk_overlap=200)
                    # embedding_func=HuggingFaceEmbeddings(), chunk_size=512, chunk_overlap=100)

    # main_rag_single_fusion(question=question, llm_name="gpt-3.5-turbo", llm_temperature=0,
    #                 embedding_func=HuggingFaceEmbeddings(), chunk_size=1000, chunk_overlap=200)

    main_rag(csv_path='results_radrag.csv', llm_name="gpt-3.5-turbo", llm_temperature=0,
             embedding_func=HuggingFaceEmbeddings(), chunk_size=512, chunk_overlap=100)