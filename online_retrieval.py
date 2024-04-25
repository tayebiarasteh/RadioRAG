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
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.utils import resample
from scipy.stats import ttest_ind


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
            "content": "You are a helpful expert medical research assistant. I have a medical question, particularly in the field of radiology. I want you to summarize the question to extract the keywords from it, in a way to be used in online searches for scientific articles about it. Return at most 5 keywords. ONLY return the most representative keywords. The keywords should be scientifically radiological."
            
            "Fist-Example-Question = {I am looking at a prostate MRI and see a lesion in the right posterolateral peripheral zone. The lesion is hypointense in T2 imaging, hyperintense in DWI, hypointense in ADC and has a strong and early signal enhancement after contrast administration. What kind of lesion could this be?}"
            "Fist-Example-Completion = {hypointense T2; hyperintense DWI; hypointense ADC; prostate lesion; right posterolateral peripheral}"
            
            "Second-Example-Question = {A 9 month-old patient presents with sudden lower abdominal pain, nausea and vomiting. The patient has a recent history of a respiratory infection. Ultrasound shows a target-sign in the right lower quadrant. What is the most likely diagnosis?}"
            "Second-Example-Completion = {lower abdominal pain; nausea and vomiting; respiratory infection; ultrasound target sign; right lower quadrant}"

            "Completion Template = {keywords separated by semicolon}"
        },
        {"role": "user", "content": query}
    ]

    response = openai_client.chat.completions.create(
        # model="gpt-4",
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



def main_rag(csv_path, llm_name="gpt-3.5-turbo", llm_temperature=0,
               embedding_func=HuggingFaceEmbeddings(), chunk_size=1000, chunk_overlap=200):

    df = pd.read_csv(csv_path)
    # updated_file_path = 'output_' + csv_path
    updated_file_path = csv_path
    questions = df['Question'].tolist()
    q_nums = df['Q-Num'].tolist()

    for idx, question in enumerate(tqdm(questions)):

        # working_df = df[df['Q-Num'] == q_nums[idx]]
        # keywords_str = working_df['Keywords_GPT-3.5-turbo'].values[0]
        # keywords = eval(keywords_str)

        # keywords = keyword_extractor(query=question)

        if llm_name == 'gpt-3.5-turbo':
            keywords = keyword_extractor(query=question)
        else:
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
        # print(f"sources: {sources}")

        row_to_update = df[df['Q-Num'] == q_nums[idx]].index
        if llm_name == 'gpt-3.5-turbo':
            df.loc[row_to_update, 'RAG GPT3.5turbo'] = completion
            df.loc[row_to_update, 'Sources RAG_GPT3.5'] = ', '.join(sources)

        if llm_name == 'gpt-4':
            df.loc[row_to_update, 'RAG GPT4'] = completion
            df.loc[row_to_update, 'Sources RAG_GPT4'] = ', '.join(sources)

        df.loc[row_to_update, 'Keywords_GPT-3.5-turbo'] = str(keywords)
        df.to_csv(updated_file_path, index=False)

    df.to_csv(updated_file_path, index=False)


def main_rag_single_fusion(question="What does malignant mean?", llm_name="gpt-3.5-turbo", llm_temperature=0,
                           embedding_func=HuggingFaceEmbeddings(), chunk_size=1000, chunk_overlap=200):
    # keywords = keyword_extractor(query=question)
    keywords = ['{contrast agent', ' percutaneous transhepatic biliary drainage', ' portal vein branches',
                ' contrast enhancement', ' biliary entry}']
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
    completion = rag_chain.invoke({"question": question})
    print("\nAnswer:", completion)
    print(f"sources: {sources}")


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



def evaluation_boxpltos():

    file_path = '/home/soroosh/Dropbox/Main files/Courses/Papers/RadioRAG/RadioQA.csv'
    file_path_RSNA = '/home/soroosh/Dropbox/Main files/Courses/Papers/RadioRAG/RSNA-2-RRGQA.csv'
    data_RSNA = pd.read_csv(file_path)
    data = pd.read_csv(file_path_RSNA)

    rag_gpt3 = data['Eval_RAG_GPT3.5-turbo'].tolist()
    rag_gpt4 = data['Eval_RAG_GPT4'].tolist()
    rag_mistral_7b = data['Eval_RAG_mistral-7b'].tolist()
    rag_mixtral_8x7b = data['Eval_RAG_Mixtral8x7b'].tolist()
    rag_llama3_8b = data['Eval_RAG_llama3-8b'].tolist()
    rag_llama3_70b = data['Eval_RAG_llama3-70b'].tolist()
    gpt3 = data['Eval_GPT-3.5'].tolist()
    gpt4 = data['Eval_GPT-4'].tolist()
    mistral_7b = data['Eval_mistral-7b'].tolist()
    mixtral_8x7b = data['Eval_mixtral-8x7b'].tolist()
    llama3_8b = data['Eval_llama3-8b'].tolist()
    llama3_70b = data['Eval_llama3-70b'].tolist()

    # Perform bootstrapping on both datasets to get accuracy distributions
    accuracy_rag_gpt3 = bootstrap_accuracy(np.array(rag_gpt3))
    accuracy_rag_gpt4 = bootstrap_accuracy(np.array(rag_gpt4))
    accuracy_rag_mistral_7b = bootstrap_accuracy(np.array(rag_mistral_7b))
    accuracy_rag_mixtral_8x7b = bootstrap_accuracy(np.array(rag_mixtral_8x7b))
    accuracy_rag_llama3_8b = bootstrap_accuracy(np.array(rag_llama3_8b))
    accuracy_rag_llama3_70b = bootstrap_accuracy(np.array(rag_llama3_70b))
    accuracy_gpt3 = bootstrap_accuracy(np.array(gpt3))
    accuracy_gpt4 = bootstrap_accuracy(np.array(gpt4))
    accuracy_mistral_7b = bootstrap_accuracy(np.array(mistral_7b))
    accuracy_mixtral_8x7b = bootstrap_accuracy(np.array(mixtral_8x7b))
    accuracy_llama3_8b = bootstrap_accuracy(np.array(llama3_8b))
    accuracy_llama3_70b = bootstrap_accuracy(np.array(llama3_70b))

    rag_gpt3_RSNA = data_RSNA['Eval_RAG_GPT3.5-turbo'].tolist()
    rag_gpt4_RSNA = data_RSNA['Eval_RAG_GPT4'].tolist()
    rag_mistral_7b_RSNA = data_RSNA['Eval_RAG_mistral-7b'].tolist()
    rag_mixtral_8x7b_RSNA = data_RSNA['Eval_RAG_Mixtral8x7b'].tolist()
    rag_llama3_8b_RSNA = data_RSNA['Eval_RAG_llama3-8b'].tolist()
    rag_llama3_70b_RSNA = data_RSNA['Eval_RAG_llama3-70b'].tolist()
    gpt3_RSNA = data_RSNA['Eval_GPT-3.5'].tolist()
    gpt4_RSNA = data_RSNA['Eval_GPT-4'].tolist()
    mistral_7b_RSNA = data_RSNA['Eval_mistral-7b'].tolist()
    mixtral_8x7b_RSNA = data_RSNA['Eval_mixtral-8x7b'].tolist()
    llama3_8b_RSNA = data_RSNA['Eval_llama3-8b'].tolist()
    llama3_70b_RSNA = data_RSNA['Eval_llama3-70b'].tolist()

    accuracy_rag_gpt3_RSNA = bootstrap_accuracy(np.array(rag_gpt3_RSNA))
    accuracy_rag_gpt4_RSNA = bootstrap_accuracy(np.array(rag_gpt4_RSNA))
    accuracy_rag_mistral_7b_RSNA = bootstrap_accuracy(np.array(rag_mistral_7b_RSNA))
    accuracy_rag_mixtral_8x7b_RSNA = bootstrap_accuracy(np.array(rag_mixtral_8x7b_RSNA))
    accuracy_rag_llama3_8b_RSNA = bootstrap_accuracy(np.array(rag_llama3_8b_RSNA))
    accuracy_rag_llama3_70b_RSNA = bootstrap_accuracy(np.array(rag_llama3_70b_RSNA))
    accuracy_gpt3_RSNA = bootstrap_accuracy(np.array(gpt3_RSNA))
    accuracy_gpt4_RSNA = bootstrap_accuracy(np.array(gpt4_RSNA))
    accuracy_mistral_7b_RSNA = bootstrap_accuracy(np.array(mistral_7b_RSNA))
    accuracy_mixtral_8x7b_RSNA = bootstrap_accuracy(np.array(mixtral_8x7b_RSNA))
    accuracy_llama3_8b_RSNA = bootstrap_accuracy(np.array(llama3_8b_RSNA))
    accuracy_llama3_70b_RSNA = bootstrap_accuracy(np.array(llama3_70b_RSNA))



    # Combine all the accuracies into a list of arrays for easier plotting
    data_to_plot = [accuracy_rag_gpt3, accuracy_rag_gpt4, accuracy_rag_mistral_7b, accuracy_rag_mixtral_8x7b, accuracy_rag_llama3_8b, accuracy_rag_llama3_70b,
                    accuracy_gpt3, accuracy_gpt4, accuracy_mistral_7b, accuracy_mixtral_8x7b, accuracy_llama3_8b, accuracy_llama3_70b]

    data_to_plot_RSNA = [accuracy_rag_gpt3_RSNA, accuracy_rag_gpt4_RSNA, accuracy_rag_mistral_7b_RSNA, accuracy_rag_mixtral_8x7b_RSNA, accuracy_rag_llama3_8b_RSNA, accuracy_rag_llama3_70b_RSNA,
                    accuracy_gpt3_RSNA, accuracy_gpt4_RSNA, accuracy_mistral_7b_RSNA, accuracy_mixtral_8x7b_RSNA, accuracy_llama3_8b_RSNA, accuracy_llama3_70b_RSNA]

    # Create a figure instance
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 16))

    # Function to configure each subplot
    def configure_plot(ax, title, data_to_plo):
        bp = ax.boxplot(data_to_plo, patch_artist=True, notch=True, vert=1, widths=0.7, showmeans=True, meanline=False,
                        meanprops={"marker": "x", "markerfacecolor": "black", "markeredgecolor": "black",
                                   "markersize": 10})

        colors = ['blue'] * 6 + ['orange'] * 6
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)

        for median in bp['medians']:
            median.set(color='black', linewidth=2)

        for whisker in bp['whiskers']:
            whisker.set(color='black', linewidth=2)
        for cap in bp['caps']:
            cap.set(color='black', linewidth=2)
        for flier in bp['fliers']:
            flier.set(marker='.', color='black', alpha=0.5)

        ax.set_xlabel('Model', fontsize=16)
        ax.set_ylabel('Accuracy', fontsize=16)
        ax.set_title(title, fontsize=18, loc='left')

        # xticklabels = ['RadioRAG+\nGPT-3.5-turbo', 'RadioRAG+\nGPT-4', 'RadioRAG+\nMistral-7B',
        #                'RadioRAG+\nMixtral-8x7B', 'GPT-3.5-turbo', 'GPT-4', 'Mistral-7B', 'Mixtral-8x7B']
        # ax.set_xticklabels(xticklabels, fontsize=14, rotation=30, ha='right')
        ax.set_xticklabels(['RRG+\nGPT-3.5-turbo', 'RRG+\nGPT-4', 'RRG+\nMistral-7B',
                            'RRG+\nMixtral-8x7B', 'RRG+\nLlama3-8B', 'RRG+\nLlama3-70B',
                            'GPT-3.5-turbo', 'GPT-4', 'Mistral-7B', 'Mixtral-8x7B', 'Llama3-8B', 'Llama3-70B'],
                           fontsize=12)  # Adjusted for 8 models

        ax.set_yticklabels(np.around(np.linspace(ax.get_yticks()[0], ax.get_yticks()[-1], len(ax.get_yticks())), 2),
                           fontsize=12)  # Increased font size for y-tick labels

        # y_ticks = np.linspace(0, 1.0, 6)
        # ax.set_ylim(0, 1.0)
        # ax.set_yticks(y_ticks)
        # ax.set_yticklabels(['{:.1f}'.format(y) for y in y_ticks], fontsize=16)

    # Configure both subplots
    configure_plot(ax1, 'A RSNA-2-RRGQA Benchmark', data_to_plot)
    configure_plot(ax2, 'B RadioQA Benchmark', data_to_plot_RSNA)

    # Adjust the space between subplots
    plt.subplots_adjust(hspace=0.3, top=0.95)

    # plt.tight_layout()
    plt.show()


# Function to bootstrap accuracy and calculate its distribution
def bootstrap_accuracy(data, n_iterations=10000):
    accuracies = []
    for _ in range(n_iterations):
        # Sample with replacement
        sample = resample(data)
        # Calculate accuracy (proportion of 1s)
        accuracy = sample.mean()
        accuracies.append(accuracy)
    return np.array(accuracies)



def evaluation_pvalues(benchmark):

    if benchmark == 'RadioQA':
        file_path = '/home/soroosh/Dropbox/Main files/Courses/Papers/RadioRAG/RadioQA.csv'
    elif benchmark == 'RSNA':
        file_path = '/home/soroosh/Dropbox/Main files/Courses/Papers/RadioRAG/RSNA-2-RRGQA.csv'
    data = pd.read_csv(file_path)

    rag_gpt3 = data['Eval_RAG_GPT3.5-turbo'].tolist()
    rag_gpt4 = data['Eval_RAG_GPT4'].tolist()
    rag_mistral_7b = data['Eval_RAG_mistral-7b'].tolist()
    rag_mixtral_8x7b = data['Eval_RAG_Mixtral8x7b'].tolist()
    rag_llama3_8b = data['Eval_RAG_llama3-8b'].tolist()
    rag_llama3_70b = data['Eval_RAG_llama3-70b'].tolist()

    gpt3 = data['Eval_GPT-3.5'].tolist()
    gpt4 = data['Eval_GPT-4'].tolist()
    mistral_7b = data['Eval_mistral-7b'].tolist()
    mixtral_8x7b = data['Eval_mixtral-8x7b'].tolist()
    llama3_8b = data['Eval_llama3-8b'].tolist()
    llama3_70b = data['Eval_llama3-70b'].tolist()

    # Perform bootstrapping on both datasets to get accuracy distributions
    accuracy_rag_gpt3 = bootstrap_accuracy(np.array(rag_gpt3))
    accuracy_rag_gpt4 = bootstrap_accuracy(np.array(rag_gpt4))
    accuracy_rag_mistral_7b = bootstrap_accuracy(np.array(rag_mistral_7b))
    accuracy_rag_mixtral_8x7b = bootstrap_accuracy(np.array(rag_mixtral_8x7b))
    accuracy_rag_llama3_8b = bootstrap_accuracy(np.array(rag_llama3_8b))
    accuracy_rag_llama3_70b = bootstrap_accuracy(np.array(rag_llama3_70b))

    accuracy_gpt3 = bootstrap_accuracy(np.array(gpt3))
    accuracy_gpt4 = bootstrap_accuracy(np.array(gpt4))
    accuracy_mistral_7b = bootstrap_accuracy(np.array(mistral_7b))
    accuracy_mixtral_8x7b = bootstrap_accuracy(np.array(mixtral_8x7b))
    accuracy_llama3_8b = bootstrap_accuracy(np.array(llama3_8b))
    accuracy_llama3_70b = bootstrap_accuracy(np.array(llama3_70b))

    # mean_accuracy_system1, std_accuracy_system1 = rag.mean(), rag.std()
    # mean_accuracy_system2, std_accuracy_system2 = gpt3.mean(), gpt3.std()

    # Output the results
    print(f"Results from 1000 iterations of bootstrapping (p-values using two-tailed unpaired t-test) for {len(rag_gpt3)} questions:\n")
    print('Accuracy values:')
    print(f"RAG (using GPT-3.5-turbo): {accuracy_rag_gpt3.mean():.2f} ± {accuracy_rag_gpt3.std():.2f} ({np.percentile(accuracy_rag_gpt3, 2.5):.2f}, {np.percentile(accuracy_rag_gpt3, 97.5):.2f})")
    print(f"RAG (using GPT-4): {accuracy_rag_gpt4.mean():.2f} ± {accuracy_rag_gpt4.std():.2f} ({np.percentile(accuracy_rag_gpt4, 2.5):.2f}, {np.percentile(accuracy_rag_gpt4, 97.5):.2f})")
    print(f"RAG (using Mistral_7b-instruct-v0.2): {accuracy_rag_mistral_7b.mean():.2f} ± {accuracy_rag_mistral_7b.std():.2f} ({np.percentile(accuracy_rag_mistral_7b, 2.5):.2f}, {np.percentile(accuracy_rag_mistral_7b, 97.5):.2f})")
    print(f"RAG (using Mixtral_8x7B-instruct-v0.1): {accuracy_rag_mixtral_8x7b.mean():.2f} ± {accuracy_rag_mixtral_8x7b.std():.2f} ({np.percentile(accuracy_rag_mixtral_8x7b, 2.5):.2f}, {np.percentile(accuracy_rag_mixtral_8x7b, 97.5):.2f})")
    print(f"RAG (using Llama3-8B): {accuracy_rag_llama3_8b.mean():.2f} ± {accuracy_rag_llama3_8b.std():.2f} ({np.percentile(accuracy_rag_llama3_8b, 2.5):.2f}, {np.percentile(accuracy_rag_llama3_8b, 97.5):.2f})")
    print(f"RAG (using Llama3-70B-instruct): {accuracy_rag_llama3_70b.mean():.2f} ± {accuracy_rag_llama3_70b.std():.2f} ({np.percentile(accuracy_rag_llama3_70b, 2.5):.2f}, {np.percentile(accuracy_rag_llama3_70b, 97.5):.2f})")

    print(f"\nNO-RAG: GPT-3.5-turbo: {accuracy_gpt3.mean():.2f} ± {accuracy_gpt3.std():.2f} ({np.percentile(accuracy_gpt3, 2.5):.2f}, {np.percentile(accuracy_gpt3, 97.5):.2f})")
    print(f"NO-RAG: GPT-4: {accuracy_gpt4.mean():.2f} ± {accuracy_gpt4.std():.2f} ({np.percentile(accuracy_gpt4, 2.5):.2f}, {np.percentile(accuracy_gpt4, 97.5):.2f})")
    print(f"NO-RAG: Mistral_7b-instruct-v0.2: {accuracy_mistral_7b.mean():.2f} ± {accuracy_mistral_7b.std():.2f} ({np.percentile(accuracy_mistral_7b, 2.5):.2f}, {np.percentile(accuracy_mistral_7b, 97.5):.2f})")
    print(f"NO-RAG: Mixtral_8x7B-instruct-v0.1: {accuracy_mixtral_8x7b.mean():.2f} ± {accuracy_mixtral_8x7b.std():.2f} ({np.percentile(accuracy_mixtral_8x7b, 2.5):.2f}, {np.percentile(accuracy_mixtral_8x7b, 97.5):.2f})")
    print(f"NO-RAG: Llama3-8B: {accuracy_llama3_8b.mean():.2f} ± {accuracy_llama3_8b.std():.2f} ({np.percentile(accuracy_llama3_8b, 2.5):.2f}, {np.percentile(accuracy_llama3_8b, 97.5):.2f})")
    print(f"NO-RAG: Llama3-70B-instruct: {accuracy_llama3_70b.mean():.2f} ± {accuracy_llama3_70b.std():.2f} ({np.percentile(accuracy_llama3_70b, 2.5):.2f}, {np.percentile(accuracy_llama3_70b, 97.5):.2f})")


    # Use a t-test to compare the two systems' accuracies
    _, p_value_gpt3 = ttest_ind(accuracy_rag_gpt3, accuracy_gpt3)
    _, p_value_gpt4 = ttest_ind(accuracy_rag_gpt3, accuracy_gpt4)
    _, p_value_mistral_7b = ttest_ind(accuracy_rag_gpt3, accuracy_mistral_7b)
    _, p_value_mixtral_8x7b = ttest_ind(accuracy_rag_gpt3, accuracy_mixtral_8x7b)
    _, p_value_llama3_8b = ttest_ind(accuracy_rag_gpt3, accuracy_llama3_8b)
    _, p_value_llama3_70b = ttest_ind(accuracy_rag_gpt3, accuracy_llama3_70b)

    _, p_value_rag_gpt4 = ttest_ind(accuracy_rag_gpt3, accuracy_rag_gpt4)
    _, p_value_rag_mistral_7b = ttest_ind(accuracy_rag_gpt3, accuracy_rag_mistral_7b)
    _, p_value_rag_mixtral_8x7b = ttest_ind(accuracy_rag_gpt3, accuracy_rag_mixtral_8x7b)
    _, p_value_rag_llama3_8b = ttest_ind(accuracy_rag_gpt3, accuracy_rag_llama3_8b)
    _, p_value_rag_llama3_70b = ttest_ind(accuracy_rag_gpt3, accuracy_rag_llama3_70b)

    print('\n**********************************************************')
    print('\n**********************************************************')
    print('\n**********************************************************')

    print('\nP-values for accuracy [RAG using GPT-3.5-turbo]:')
    print(f"RAG vs. GPT-3.5-turbo: {p_value_gpt3:.3f}")
    print(f"RAG vs. GPT-4: {p_value_gpt4:.3f}")
    print(f"RAG vs. Mistral_7b-instruct-v0.2: {p_value_mistral_7b:.3f}")
    print(f"RAG vs. Mixtral_8x7B-instruct-v0.1: {p_value_mixtral_8x7b:.3f}")
    print(f"RAG vs. llama3_8b: {p_value_llama3_8b:.3f}")
    print(f"RAG vs. llama3_70b: {p_value_llama3_70b:.3f}")
    print(f"RAG vs. RAG+GPT-4: {p_value_rag_gpt4:.3f}")
    print(f"RAG vs. RAG+Mistral_7b: {p_value_rag_mistral_7b:.3f}")
    print(f"RAG vs. RAG+Mixtral: {p_value_rag_mixtral_8x7b:.3f}")
    print(f"RAG vs. RAG+llama3_8b: {p_value_rag_llama3_8b:.3f}")
    print(f"RAG vs. RAG+llama3_70b: {p_value_rag_llama3_70b:.3f}")
    print('\n**********************************************************')


    # Use a t-test to compare the two systems' accuracies
    _, p_value_gpt3 = ttest_ind(accuracy_rag_gpt4, accuracy_gpt3)
    _, p_value_gpt4 = ttest_ind(accuracy_rag_gpt4, accuracy_gpt4)
    _, p_value_mistral_7b = ttest_ind(accuracy_rag_gpt4, accuracy_mistral_7b)
    _, p_value_mixtral_8x7b = ttest_ind(accuracy_rag_gpt4, accuracy_mixtral_8x7b)
    _, p_value_llama3_8b = ttest_ind(accuracy_rag_gpt4, accuracy_llama3_8b)
    _, p_value_llama3_70b = ttest_ind(accuracy_rag_gpt4, accuracy_llama3_70b)

    _, p_value_rag_gpt3 = ttest_ind(accuracy_rag_gpt4, accuracy_rag_gpt3)
    _, p_value_rag_mistral_7b = ttest_ind(accuracy_rag_gpt4, accuracy_rag_mistral_7b)
    _, p_value_rag_mixtral_8x7b = ttest_ind(accuracy_rag_gpt4, accuracy_rag_mixtral_8x7b)
    _, p_value_rag_llama3_8b = ttest_ind(accuracy_rag_gpt4, accuracy_rag_llama3_8b)
    _, p_value_rag_llama3_70b = ttest_ind(accuracy_rag_gpt4, accuracy_rag_llama3_70b)

    print('\nP-values for accuracy [RAG using GPT-4]:')
    print(f"RAG vs. GPT-3.5-turbo: {p_value_gpt3:.3f}")
    print(f"RAG vs. GPT-4: {p_value_gpt4:.3f}")
    print(f"RAG vs. Mistral_7b: {p_value_mistral_7b:.3f}")
    print(f"RAG vs. Mixtral_8x7B: {p_value_mixtral_8x7b:.3f}")
    print(f"RAG vs. llama3_8b: {p_value_llama3_8b:.3f}")
    print(f"RAG vs. llama3_70b: {p_value_llama3_70b:.3f}")
    print(f"RAG vs. RAG+GPT-4: {p_value_rag_gpt3:.3f}")
    print(f"RAG vs. RAG+Mistral_7b: {p_value_rag_mistral_7b:.3f}")
    print(f"RAG vs. RAG+Mixtral_8x7B: {p_value_rag_mixtral_8x7b:.3f}")
    print(f"RAG vs. RAG+llama3_8b: {p_value_rag_llama3_8b:.3f}")
    print(f"RAG vs. RAG+llama3_70b: {p_value_rag_llama3_70b:.3f}")
    print('\n**********************************************************')


    # Use a t-test to compare the two systems' accuracies
    _, p_value_gpt3 = ttest_ind(accuracy_rag_mistral_7b, accuracy_gpt3)
    _, p_value_gpt4 = ttest_ind(accuracy_rag_mistral_7b, accuracy_gpt4)
    _, p_value_mistral_7b = ttest_ind(accuracy_rag_mistral_7b, accuracy_mistral_7b)
    _, p_value_mixtral_8x7b = ttest_ind(accuracy_rag_mistral_7b, accuracy_mixtral_8x7b)
    _, p_value_llama3_8b = ttest_ind(accuracy_rag_mistral_7b, accuracy_llama3_8b)
    _, p_value_llama3_70b = ttest_ind(accuracy_rag_mistral_7b, accuracy_llama3_70b)

    _, p_value_rag_gpt3 = ttest_ind(accuracy_rag_mistral_7b, accuracy_rag_gpt3)
    _, p_value_rag_gpt4 = ttest_ind(accuracy_rag_mistral_7b, accuracy_rag_gpt4)
    _, p_value_rag_mixtral_8x7b = ttest_ind(accuracy_rag_mistral_7b, accuracy_rag_mixtral_8x7b)
    _, p_value_rag_llama3_8b = ttest_ind(accuracy_rag_mistral_7b, accuracy_rag_llama3_8b)
    _, p_value_rag_llama3_70b = ttest_ind(accuracy_rag_mistral_7b, accuracy_rag_llama3_70b)

    print('\nP-values for accuracy [RAG using Mistral_7b-instruct-v0.1]:')
    print(f"RAG vs. GPT-3.5-turbo: {p_value_gpt3:.3f}")
    print(f"RAG vs. GPT-4: {p_value_gpt4:.3f}")
    print(f"RAG vs. Mistral_7b: {p_value_mistral_7b:.3f}")
    print(f"RAG vs. Mixtral_8x7B: {p_value_mixtral_8x7b:.3f}")
    print(f"RAG vs. llama3_8b: {p_value_llama3_8b:.3f}")
    print(f"RAG vs. llama3_70b: {p_value_llama3_70b:.3f}")
    print(f"RAG vs. RAG+GPT-3: {p_value_rag_gpt3:.3f}")
    print(f"RAG vs. RAG+GPT-4: {p_value_rag_gpt4:.3f}")
    print(f"RAG vs. RAG+Mixtral_8x7B: {p_value_rag_mistral_7b:.3f}")
    print(f"RAG vs. RAG+llama3_8b: {p_value_rag_llama3_8b:.3f}")
    print(f"RAG vs. RAG+llama3_70b: {p_value_rag_llama3_70b:.3f}")
    print('\n**********************************************************')


    # Use a t-test to compare the two systems' accuracies
    _, p_value_gpt3 = ttest_ind(accuracy_rag_mixtral_8x7b, accuracy_gpt3)
    _, p_value_gpt4 = ttest_ind(accuracy_rag_mixtral_8x7b, accuracy_gpt4)
    _, p_value_mistral_7b = ttest_ind(accuracy_rag_mixtral_8x7b, accuracy_mistral_7b)
    _, p_value_mixtral_8x7b = ttest_ind(accuracy_rag_mixtral_8x7b, accuracy_mixtral_8x7b)
    _, p_value_llama3_8b = ttest_ind(accuracy_rag_mixtral_8x7b, accuracy_llama3_8b)
    _, p_value_llama3_70b = ttest_ind(accuracy_rag_mixtral_8x7b, accuracy_llama3_70b)

    _, p_value_rag_gpt3 = ttest_ind(accuracy_rag_mixtral_8x7b, accuracy_rag_gpt3)
    _, p_value_rag_gpt4 = ttest_ind(accuracy_rag_mixtral_8x7b, accuracy_rag_gpt4)
    _, p_value_rag_mistral_7b = ttest_ind(accuracy_rag_mixtral_8x7b, accuracy_rag_mistral_7b)
    _, p_value_rag_llama3_8b = ttest_ind(accuracy_rag_mixtral_8x7b, accuracy_rag_llama3_8b)
    _, p_value_rag_llama3_70b = ttest_ind(accuracy_rag_mixtral_8x7b, accuracy_rag_llama3_70b)

    print('\nP-values for accuracy [RAG using Mixtral_8x7B-instruct-v0.1]:')
    print(f"RAG vs. GPT-3.5-turbo: {p_value_gpt3:.3f}")
    print(f"RAG vs. GPT-4: {p_value_gpt4:.3f}")
    print(f"RAG vs. Mistral_7b: {p_value_mistral_7b:.3f}")
    print(f"RAG vs. Mixtral_8x7B: {p_value_mixtral_8x7b:.3f}")
    print(f"RAG vs. llama3_8b: {p_value_llama3_8b:.3f}")
    print(f"RAG vs. llama3_70b: {p_value_llama3_70b:.3f}")
    print(f"RAG vs. RAG+GPT-3: {p_value_rag_gpt3:.3f}")
    print(f"RAG vs. RAG+GPT-4: {p_value_rag_gpt4:.3f}")
    print(f"RAG vs. RAG+Mistral_7b: {p_value_rag_mistral_7b:.3f}")
    print(f"RAG vs. RAG+llama3_8b: {p_value_rag_llama3_8b:.3f}")
    print(f"RAG vs. RAG+llama3_70b: {p_value_rag_llama3_70b:.3f}")
    print('\n**********************************************************')


    # Use a t-test to compare the two systems' accuracies
    _, p_value_gpt3 = ttest_ind(accuracy_rag_llama3_8b, accuracy_gpt3)
    _, p_value_gpt4 = ttest_ind(accuracy_rag_llama3_8b, accuracy_gpt4)
    _, p_value_mistral_7b = ttest_ind(accuracy_rag_llama3_8b, accuracy_mistral_7b)
    _, p_value_mixtral_8x7b = ttest_ind(accuracy_rag_llama3_8b, accuracy_mixtral_8x7b)
    _, p_value_llama3_8b = ttest_ind(accuracy_rag_llama3_8b, accuracy_llama3_8b)
    _, p_value_llama3_70b = ttest_ind(accuracy_rag_llama3_8b, accuracy_llama3_70b)

    _, p_value_rag_gpt3 = ttest_ind(accuracy_rag_llama3_8b, accuracy_rag_gpt3)
    _, p_value_rag_gpt4 = ttest_ind(accuracy_rag_llama3_8b, accuracy_rag_gpt4)
    _, p_value_rag_mistral_7b = ttest_ind(accuracy_rag_llama3_8b, accuracy_rag_mistral_7b)
    _, p_value_rag_mixtral_8x7b = ttest_ind(accuracy_rag_llama3_8b, accuracy_rag_mixtral_8x7b)
    _, p_value_rag_llama3_70b = ttest_ind(accuracy_rag_llama3_8b, accuracy_rag_llama3_70b)

    print('\nP-values for accuracy [RAG using llama3-8B]:')
    print(f"RAG vs. GPT-3.5-turbo: {p_value_gpt3:.3f}")
    print(f"RAG vs. GPT-4: {p_value_gpt4:.3f}")
    print(f"RAG vs. Mistral_7b: {p_value_mistral_7b:.3f}")
    print(f"RAG vs. Mixtral_8x7B: {p_value_mixtral_8x7b:.3f}")
    print(f"RAG vs. llama3_8b: {p_value_llama3_8b:.3f}")
    print(f"RAG vs. llama3_70b: {p_value_llama3_70b:.3f}")
    print(f"RAG vs. RAG+GPT-3: {p_value_rag_gpt3:.3f}")
    print(f"RAG vs. RAG+GPT-4: {p_value_rag_gpt4:.3f}")
    print(f"RAG vs. RAG+Mistral_7b: {p_value_rag_mistral_7b:.3f}")
    print(f"RAG vs. RAG+Mixtral_8x7B: {p_value_rag_mixtral_8x7b:.3f}")
    print(f"RAG vs. RAG+llama3_70b: {p_value_rag_llama3_70b:.3f}")
    print('\n**********************************************************')


    # Use a t-test to compare the two systems' accuracies
    _, p_value_gpt3 = ttest_ind(accuracy_rag_llama3_70b, accuracy_gpt3)
    _, p_value_gpt4 = ttest_ind(accuracy_rag_llama3_70b, accuracy_gpt4)
    _, p_value_mistral_7b = ttest_ind(accuracy_rag_llama3_70b, accuracy_mistral_7b)
    _, p_value_mixtral_8x7b = ttest_ind(accuracy_rag_llama3_70b, accuracy_mixtral_8x7b)
    _, p_value_llama3_8b = ttest_ind(accuracy_rag_llama3_70b, accuracy_llama3_8b)
    _, p_value_llama3_70b = ttest_ind(accuracy_rag_llama3_70b, accuracy_llama3_70b)

    _, p_value_rag_gpt3 = ttest_ind(accuracy_rag_llama3_70b, accuracy_rag_gpt3)
    _, p_value_rag_gpt4 = ttest_ind(accuracy_rag_llama3_70b, accuracy_rag_gpt4)
    _, p_value_rag_mistral_7b = ttest_ind(accuracy_rag_llama3_70b, accuracy_rag_mistral_7b)
    _, p_value_rag_mixtral_8x7b = ttest_ind(accuracy_rag_llama3_70b, accuracy_rag_mixtral_8x7b)
    _, p_value_rag_llama3_8b = ttest_ind(accuracy_rag_llama3_70b, accuracy_rag_llama3_8b)

    print('\nP-values for accuracy [RAG using llama3-70B]:')
    print(f"RAG vs. GPT-3.5-turbo: {p_value_gpt3:.3f}")
    print(f"RAG vs. GPT-4: {p_value_gpt4:.3f}")
    print(f"RAG vs. Mistral_7b: {p_value_mistral_7b:.3f}")
    print(f"RAG vs. Mixtral_8x7B: {p_value_mixtral_8x7b:.3f}")
    print(f"RAG vs. llama3_8b: {p_value_llama3_8b:.3f}")
    print(f"RAG vs. llama3_70b: {p_value_llama3_70b:.3f}")
    print(f"RAG vs. RAG+GPT-3: {p_value_rag_gpt3:.3f}")
    print(f"RAG vs. RAG+GPT-4: {p_value_rag_gpt4:.3f}")
    print(f"RAG vs. RAG+Mistral_7b: {p_value_rag_mistral_7b:.3f}")
    print(f"RAG vs. RAG+Mixtral_8x7B: {p_value_rag_mixtral_8x7b:.3f}")
    print(f"RAG vs. RAG+llama3_8b: {p_value_rag_llama3_8b:.3f}")
    print('\n**********************************************************')



def per_subspecialty_evaluation_withboostrapping(benchmark):

    if benchmark == 'RadioQA':
        file_path = '/home/soroosh/Dropbox/Main files/Courses/Papers/RadioRAG/RadioQA.csv'
    elif benchmark == 'RSNA':
        file_path = '/home/soroosh/Dropbox/Main files/Courses/Papers/RadioRAG/RSNA-CCA-QA.csv'
    data_org = pd.read_csv(file_path)

    subspecialties = ['Breast Imaging', 'Cardiac', 'Chest', 'Computed Tomography', 'Emergency Radiology', 'Gastrointestinal',
                      'Genitourinary', 'Head and Neck', 'MRI', 'Molecular Imaging',
                      'Musculoskeletal', 'Neuroradiology', 'Nuclear Medicine', 'Obstetrics/Gynecology', 'Oncologic Imaging',
                      'Pediatric', 'Radiation Oncology', 'Ultrasound', 'Vascular Imaging']

    for subspecialty in subspecialties:
        data = data_org[data_org[subspecialty] == 1]

        rag_gpt3 = data['Eval_RAG_GPT3.5-turbo'].tolist()
        rag_gpt4 = data['Eval_RAG_GPT4'].tolist()
        rag_mistral_7b = data['Eval_RAG_mistral-7b'].tolist()
        rag_mixtral_8x7b = data['Eval_RAG_Mixtral8x7b'].tolist()
        rag_llama3_8b = data['Eval_RAG_llama3-8b'].tolist()
        rag_llama3_70b = data['Eval_RAG_llama3-70b'].tolist()

        gpt3 = data['Eval_GPT-3.5'].tolist()
        gpt4 = data['Eval_GPT-4'].tolist()
        mistral_7b = data['Eval_mistral-7b'].tolist()
        mixtral_8x7b = data['Eval_mixtral-8x7b'].tolist()
        llama3_8b = data['Eval_llama3-8b'].tolist()
        llama3_70b = data['Eval_llama3-70b'].tolist()

        # Perform bootstrapping on both datasets to get accuracy distributions
        accuracy_rag_gpt3 = bootstrap_accuracy(np.array(rag_gpt3))
        accuracy_rag_gpt4 = bootstrap_accuracy(np.array(rag_gpt4))
        accuracy_rag_mistral_7b = bootstrap_accuracy(np.array(rag_mistral_7b))
        accuracy_rag_mixtral_8x7b = bootstrap_accuracy(np.array(rag_mixtral_8x7b))
        accuracy_rag_llama3_8b = bootstrap_accuracy(np.array(rag_llama3_8b))
        accuracy_rag_llama3_70b = bootstrap_accuracy(np.array(rag_llama3_70b))

        accuracy_gpt3 = bootstrap_accuracy(np.array(gpt3))
        accuracy_gpt4 = bootstrap_accuracy(np.array(gpt4))
        accuracy_mistral_7b = bootstrap_accuracy(np.array(mistral_7b))
        accuracy_mixtral_8x7b = bootstrap_accuracy(np.array(mixtral_8x7b))
        accuracy_llama3_8b = bootstrap_accuracy(np.array(llama3_8b))
        accuracy_llama3_70b = bootstrap_accuracy(np.array(llama3_70b))

        # Output the results
        print(f"\nSubspecialty: {subspecialty} ({len(rag_gpt3)} questions)")
        print(f"************** RAG ***************")
        print(f"GPT-3.5-turbo: {accuracy_rag_gpt3.mean():.2f} ± {accuracy_rag_gpt3.std():.2f} | "
              f"GPT-4: {accuracy_rag_gpt4.mean():.2f} ± {accuracy_rag_gpt4.std():.2f} | "
              f"Mistral-7b: {accuracy_rag_mistral_7b.mean():.2f} ± {accuracy_rag_mistral_7b.std():.2f} | "
              f"Mixtral-8x7B: {accuracy_rag_mixtral_8x7b.mean():.2f} ± {accuracy_rag_mixtral_8x7b.std():.2f} | "
              f"Llama3-8B: {accuracy_rag_llama3_8b.mean():.2f} ± {accuracy_rag_llama3_8b.std():.2f} | "
              f"Llama3-70B: {accuracy_rag_llama3_70b.mean():.2f} ± {accuracy_rag_llama3_70b.std():.2f}")

        print(f"************** NO-RAG ***************")
        print(f"GPT-3.5-turbo: {accuracy_gpt3.mean():.2f} ± {accuracy_gpt3.std():.2f} | "
              f"GPT-4: {accuracy_gpt4.mean():.2f} ± {accuracy_gpt4.std():.2f} | "
              f"Mistral-7b: {accuracy_mistral_7b.mean():.2f} ± {accuracy_mistral_7b.std():.2f} | "
              f"Mixtral-8x7B: {accuracy_mixtral_8x7b.mean():.2f} ± {accuracy_mixtral_8x7b.std():.2f} | "
              f"Llama3-8B: {accuracy_llama3_8b.mean():.2f} ± {accuracy_llama3_8b.std():.2f} | "
              f"Llama3-70B-instruct: {accuracy_llama3_70b.mean():.2f} ± {accuracy_llama3_70b.std():.2f}")


def per_subspecialty_evaluation(benchmark):

    if benchmark == 'RadioQA':
        file_path = '/home/soroosh/Dropbox/Main files/Courses/Papers/RadioRAG/RadioQA.csv'
    elif benchmark == 'RSNA':
        file_path = '/home/soroosh/Dropbox/Main files/Courses/Papers/RadioRAG/RSNA-2-RRGQA.csv'
    data_org = pd.read_csv(file_path)

    subspecialties = ['Breast Imaging', 'Cardiac', 'Chest', 'Computed Tomography', 'Emergency Radiology', 'Gastrointestinal',
                      'Genitourinary', 'Head and Neck', 'MRI', 'Molecular Imaging',
                      'Musculoskeletal', 'Neuroradiology', 'Nuclear Medicine', 'Obstetrics/Gynecology', 'Oncologic Imaging',
                      'Pediatric', 'Radiation Oncology', 'Ultrasound', 'Vascular Imaging']

    for subspecialty in subspecialties:
        data = data_org[data_org[subspecialty] == 1]

        rag_gpt3 = data['Eval_RAG_GPT3.5-turbo'].tolist()
        rag_gpt4 = data['Eval_RAG_GPT4'].tolist()
        rag_mistral_7b = data['Eval_RAG_mistral-7b'].tolist()
        rag_mixtral_8x7b = data['Eval_RAG_Mixtral8x7b'].tolist()
        rag_llama3_8b = data['Eval_RAG_llama3-8b'].tolist()
        rag_llama3_70b = data['Eval_RAG_llama3-70b'].tolist()

        gpt3 = data['Eval_GPT-3.5'].tolist()
        gpt4 = data['Eval_GPT-4'].tolist()
        mistral_7b = data['Eval_mistral-7b'].tolist()
        mixtral_8x7b = data['Eval_mixtral-8x7b'].tolist()
        llama3_8b = data['Eval_llama3-8b'].tolist()
        llama3_70b = data['Eval_llama3-70b'].tolist()

        # Perform bootstrapping on both datasets to get accuracy distributions
        accuracy_rag_gpt3 = np.array(rag_gpt3).mean()
        accuracy_rag_gpt4 = np.array(rag_gpt4).mean()
        accuracy_rag_mistral_7b = np.array(rag_mistral_7b).mean()
        accuracy_rag_mixtral_8x7b = np.array(rag_mixtral_8x7b).mean()
        accuracy_rag_llama3_8b = np.array(rag_llama3_8b).mean()
        accuracy_rag_llama3_70b = np.array(rag_llama3_70b).mean()
        rag_average = int(accuracy_rag_gpt3 + accuracy_rag_gpt4 + accuracy_rag_mistral_7b + accuracy_rag_mixtral_8x7b + accuracy_rag_llama3_8b + accuracy_rag_llama3_70b) / 6

        accuracy_gpt3 = np.array(gpt3).mean()
        accuracy_gpt4 = np.array(gpt4).mean()
        accuracy_mistral_7b = np.array(mistral_7b).mean()
        accuracy_mixtral_8x7b = np.array(mixtral_8x7b).mean()
        accuracy_llama3_8b = np.array(llama3_8b).mean()
        accuracy_llama3_70b = np.array(llama3_70b).mean()
        normal_average = int(accuracy_gpt3 + accuracy_gpt4 + accuracy_mistral_7b + accuracy_mixtral_8x7b + accuracy_llama3_8b + accuracy_llama3_70b) / 6

        # Output the results
        print(f"\nSubspecialty: {subspecialty} ({len(rag_gpt3)} questions)")
        print(f"************** RAG ***************")
        print(f"GPT-3.5-turbo: {accuracy_rag_gpt3:.2f} | "
              f"GPT-4: {accuracy_rag_gpt4:.2f} | "
              f"Mistral-7b: {accuracy_rag_mistral_7b:.2f} | "
              f"Mixtral-8x7B: {accuracy_rag_mixtral_8x7b:.2f} | "
              f"Llama3-8B: {accuracy_rag_llama3_8b:.2f} | "
              f"Llama3-70B: {accuracy_rag_llama3_70b:.2f} | "
              f"Average: {rag_average:.2f}")

        print(f"************** NO-RAG ***************")
        print(f"GPT-3.5-turbo: {accuracy_gpt3:.2f} | "
              f"GPT-4: {accuracy_gpt4:.2f} | "
              f"Mistral-7b: {accuracy_mistral_7b:.2f} | "
              f"Mixtral-8x7B: {accuracy_mixtral_8x7b:.2f} | "
              f"Llama3-8B: {accuracy_llama3_8b:.2f} | "
              f"Llama3-70B-instruct: {accuracy_llama3_70b:.2f} | "
              f"Llama3-70B-instruct: {normal_average:.2f}")


def subspecialty_statistics():

    file_path = '/home/soroosh/Dropbox/Main files/Courses/Papers/RadioRAG/RSNA-2-RRGQA.csv'
    data_org = pd.read_csv(file_path)

    total_len = len(data_org)

    subspecialties = ['Breast Imaging', 'Cardiac', 'Chest', 'Computed Tomography', 'Emergency Radiology', 'Gastrointestinal',
                      'Genitourinary', 'Head and Neck', 'MRI', 'Molecular Imaging',
                      'Musculoskeletal', 'Neuroradiology', 'Nuclear Medicine', 'Obstetrics/Gynecology', 'Oncologic Imaging',
                      'Pediatric', 'Radiation Oncology', 'Ultrasound', 'Vascular Imaging']

    for subspecialty in subspecialties:
        count = data_org[subspecialty].sum()
        count = int(count)

        # Output the results
        print(f"{subspecialty}: {count} ({(count/total_len)*100:.0f}%)")



def completeness_plots():

    file_path_RadioQA = '/home/soroosh/Dropbox/Main files/Courses/Papers/RadioRAG/RadioQA.csv'
    file_path = '/home/soroosh/Dropbox/Main files/Courses/Papers/RadioRAG/RSNA-2-RRGQA.csv'

    data_RadioQA = pd.read_csv(file_path_RadioQA)
    data = pd.read_csv(file_path)


    method_means = data.drop(columns=["Q-Num", "Eval_RAG_GPT3.5-turbo", "Eval_RAG_GPT4", "Eval_RAG_mistral-7b", "Eval_RAG_Mixtral8x7b",
                                      "Eval_RAG_llama3-8b", "Eval_RAG_llama3-70b", "Eval_GPT-3.5", "Eval_GPT-4", "Eval_mistral-7b", "Eval_mixtral-8x7b",
                                      "Eval_llama3-8b", "Eval_llama3-70b", "Question", "Ground truth answer", "age", "gender", "RAG GPT3.5turbo",
                                      "Sources RAG_GPT3.5", "Keywords_GPT-3.5-turbo", "RAG GPT4", "Sources RAG_GPT4", "RAG mistral-7b-instruct-v0.2",
                                      "Sources RAG mistral-7b-instruct-v0.2", "RAG Mixtral-8x7b", "Sources RAG Mixtral-8x7b", "RAG llama3-8b",
                                      "Sources RAG llama3-8b", "RAG llama3-70b", "Sources RAG llama3-70b", "BASELINE GPT-3.5", "BASELINE GPT-4",
                                      "BASELINE mistral-7b-instruct-v0.2", "BASELINE mixtral-8x7b", "BASELINE llama3-8b", "BASELINE llama3-70b",
                                      "Case_DOI", "Subspecialty",'Breast Imaging', 'Cardiac', 'Chest', 'Computed Tomography', 'Emergency Radiology', 'Gastrointestinal',
                                       'Genitourinary', 'Head and Neck', 'MRI', 'Molecular Imaging', "Interventional Radiology", "General/Other",
                                       'Musculoskeletal', 'Neuroradiology', 'Nuclear Medicine', 'Obstetrics/Gynecology', 'Oncologic Imaging',
                                       'Pediatric', 'Radiation Oncology', 'Ultrasound', 'Vascular Imaging', 'fact_RAG_GPT3.5-turbo', 'fact_RAG_GPT4',
                                      'fact_RAG_mistral-7b', 'fact_RAG_Mixtral8x7b', 'fact_RAG_llama3-8b', 'fact_RAG_llama3-70b']).mean() * 100
    method_percentages = method_means.round(0).astype(int)

    method_means_RadioQA = data_RadioQA.drop(columns=["Q-Num", "Eval_RAG_GPT3.5-turbo", "Eval_RAG_GPT4", "Eval_RAG_mistral-7b", "Eval_RAG_Mixtral8x7b",
                                      "Eval_RAG_llama3-8b", "Eval_RAG_llama3-70b", "Eval_GPT-3.5", "Eval_GPT-4", "Eval_mistral-7b", "Eval_mixtral-8x7b",
                                      "Eval_llama3-8b", "Eval_llama3-70b", "Question", "Ground truth answer", "RAG GPT3.5turbo",
                                      "Sources RAG_GPT3.5", "Keywords_GPT-3.5-turbo", "RAG GPT4", "Sources RAG_GPT4", "RAG mistral-7b-instruct-v0.2",
                                      "Sources RAG mistral-7b-instruct-v0.2", "RAG Mixtral-8x7b", "Sources RAG Mixtral-8x7b", "RAG llama3-8b",
                                      "Sources RAG llama3-8b", "RAG llama3-70b", "Sources RAG llama3-70b", "BASELINE GPT-3.5", "BASELINE GPT-4",
                                      "BASELINE mistral-7b-instruct-v0.2", "BASELINE mixtral-8x7b", "BASELINE llama3-8b", "BASELINE llama3-70b", 'fact_RAG_GPT3.5-turbo', 'fact_RAG_GPT4',
                                      'fact_RAG_mistral-7b', 'fact_RAG_Mixtral8x7b', 'fact_RAG_llama3-8b', 'fact_RAG_llama3-70b']).mean() * 100
    method_percentages_RadioQA = method_means_RadioQA.round(0).astype(int)

    # Set up the figure and subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 16))

    # Define colors for the bars and titles
    colors = ['blue'] * 6 + ['orange'] * 6
    titles = ['A RSNA-2-RRGQA Benchmark', 'B RadioQA Benchmark']

    # Plot data for all methods in both ax1 and ax2 with specified changes
    for ax, title, method_percentage in zip([ax1, ax2], titles, [method_percentages, method_percentages_RadioQA]):
        method_percentage.plot(kind='bar', color=colors, ax=ax, width=0.25)
        ax.set_title(title, fontsize=18, loc='left')
        ax.set_xlabel('Model', fontsize=16)
        ax.set_ylabel('Completeness [%]', fontsize=16)
        ax.set_ylim(0, 100)
        ax.grid(False)  # Remove grid lines
        ax.set_xticklabels(['RRG+\nGPT-3.5-turbo', 'RRG+\nGPT-4', 'RRG+\nMistral-7B',
                            'RRG+\nMixtral-8x7B', 'RRG+\nLlama3-8B', 'RRG+\nLlama3-70B',
                            'GPT-3.5-turbo', 'GPT-4', 'Mistral-7B', 'Mixtral-8x7B', 'Llama3-8B', 'Llama3-70B'],
                           fontsize=12, rotation=0, ha="center")

        ax.set_yticklabels(np.linspace(ax.get_yticks()[0], ax.get_yticks()[-1], len(ax.get_yticks())).astype(int), fontsize=12)

        # Add percentage labels above bars
        for i in ax.patches:
            ax.text(i.get_x() + i.get_width() / 2, i.get_height() + 1, f'{i.get_height()}%', ha='center', va='bottom',
                    fontsize=14)

    # Set the general title for the figure
    # fig.suptitle('Completeness Results', fontsize=20, va='bottom')

    # Adjust the space between subplots
    plt.subplots_adjust(hspace=0.3, top=0.95)

    # Show the plot
    plt.show()



def factuality_plots():

    # file_path_RadioQA = '/home/soroosh/Dropbox/Main files/Courses/Papers/RadioRAG/RadioQA.csv'
    file_path_RadioQA = '/home/soroosh/RadioQA_factuality.csv'
    # file_path = '/home/soroosh/Dropbox/Main files/Courses/Papers/RadioRAG/RSNA-2-RRGQA.csv'
    file_path = '/home/soroosh/RSNA-CCA-QA_factuality.csv'

    data_RadioQA = pd.read_csv(file_path_RadioQA)
    data = pd.read_csv(file_path)


    method_means = data.drop(columns=["Q-Num", "Eval_RAG_GPT3.5-turbo", "Eval_RAG_GPT4", "Eval_RAG_mistral-7b", "Eval_RAG_Mixtral8x7b",
                                      "Eval_RAG_llama3-8b", "Eval_RAG_llama3-70b", "Eval_GPT-3.5", "Eval_GPT-4", "Eval_mistral-7b", "Eval_mixtral-8x7b",
                                      "Eval_llama3-8b", "Eval_llama3-70b", "Question", "Ground truth answer", "age", "gender", "RAG GPT3.5turbo",
                                      "Sources RAG_GPT3.5", "Keywords_GPT-3.5-turbo", "RAG GPT4", "Sources RAG_GPT4", "RAG mistral-7b-instruct-v0.2",
                                      "Sources RAG mistral-7b-instruct-v0.2", "RAG Mixtral-8x7b", "Sources RAG Mixtral-8x7b", "RAG llama3-8b",
                                      "Sources RAG llama3-8b", "RAG llama3-70b", "Sources RAG llama3-70b", "BASELINE GPT-3.5", "BASELINE GPT-4",
                                      "BASELINE mistral-7b-instruct-v0.2", "BASELINE mixtral-8x7b", "BASELINE llama3-8b", "BASELINE llama3-70b",
                                      "Case_DOI", "Subspecialty",'Breast Imaging', 'Cardiac', 'Chest', 'Computed Tomography', 'Emergency Radiology', 'Gastrointestinal',
                                       'Genitourinary', 'Head and Neck', 'MRI', 'Molecular Imaging', "Interventional Radiology", "General/Other",
                                       'Musculoskeletal', 'Neuroradiology', 'Nuclear Medicine', 'Obstetrics/Gynecology', 'Oncologic Imaging',
                                       'Pediatric', 'Radiation Oncology', 'Ultrasound', 'Vascular Imaging', 'Comp_RAG_GPT3.5-turbo', 'Comp_RAG_GPT4',
                                      'Comp_RAG_mistral-7b', 'Comp_RAG_Mixtral8x7b', 'Comp_RAG_llama3-8b', 'Comp_RAG_llama3-70b', 'Comp_GPT-3.5', 'Comp_GPT-4',
                                      'Comp_mistral-7b', 'Comp_mixtral-8x7b', 'Comp_llama3-8b', 'Comp_llama3-70b']).mean() * 100
    method_percentages = method_means.round(0).astype(int)

    method_means_RadioQA = data_RadioQA.drop(columns=["Q-Num", "Eval_RAG_GPT3.5-turbo", "Eval_RAG_GPT4", "Eval_RAG_mistral-7b", "Eval_RAG_Mixtral8x7b",
                                      "Eval_RAG_llama3-8b", "Eval_RAG_llama3-70b", "Eval_GPT-3.5", "Eval_GPT-4", "Eval_mistral-7b", "Eval_mixtral-8x7b",
                                      "Eval_llama3-8b", "Eval_llama3-70b", "Question", "Ground truth answer", "RAG GPT3.5turbo",
                                      "Sources RAG_GPT3.5", "Keywords_GPT-3.5-turbo", "RAG GPT4", "Sources RAG_GPT4", "RAG mistral-7b-instruct-v0.2",
                                      "Sources RAG mistral-7b-instruct-v0.2", "RAG Mixtral-8x7b", "Sources RAG Mixtral-8x7b", "RAG llama3-8b",
                                      "Sources RAG llama3-8b", "RAG llama3-70b", "Sources RAG llama3-70b", "BASELINE GPT-3.5", "BASELINE GPT-4",
                                      "BASELINE mistral-7b-instruct-v0.2", "BASELINE mixtral-8x7b", "BASELINE llama3-8b", "BASELINE llama3-70b", 'Comp_RAG_GPT3.5-turbo', 'Comp_RAG_GPT4',
                                      'Comp_RAG_mistral-7b', 'Comp_RAG_Mixtral8x7b', 'Comp_RAG_llama3-8b', 'Comp_RAG_llama3-70b', 'Comp_GPT-3.5', 'Comp_GPT-4',
                                      'Comp_mistral-7b', 'Comp_mixtral-8x7b', 'Comp_llama3-8b', 'Comp_llama3-70b']).mean() * 100
    method_percentages_RadioQA = method_means_RadioQA.round(0).astype(int)

    # Set up the figure and subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 16))

    # Define colors for the bars and titles
    colors = ['blue'] * 6
    titles = ['A RSNA-2-RRGQA Benchmark', 'B RadioQA Benchmark']

    # Plot data for all methods in both ax1 and ax2 with specified changes
    for ax, title, method_percentage in zip([ax1, ax2], titles, [method_percentages, method_percentages_RadioQA]):
        method_percentage.plot(kind='bar', color=colors, ax=ax, width=0.25)
        ax.set_title(title, fontsize=20, loc='left')
        ax.set_xlabel('Model', fontsize=18)
        ax.set_ylabel('Factuality [%]', fontsize=18)
        ax.set_ylim(0, 100)
        ax.grid(False)  # Remove grid lines
        ax.set_xticklabels(['RRG+\nGPT-3.5-turbo', 'RRG+\nGPT-4', 'RRG+\nMistral-7B',
                            'RRG+\nMixtral-8x7B', 'RRG+\nLlama3-8B', 'RRG+\nLlama3-70B'],
                           fontsize=14, rotation=0, ha="center")
        ax.set_yticklabels(np.linspace(ax.get_yticks()[0], ax.get_yticks()[-1], len(ax.get_yticks())).astype(int), fontsize=14)

        # Add percentage labels above bars
        for i in ax.patches:
            ax.text(i.get_x() + i.get_width() / 2, i.get_height() + 1, f'{i.get_height()}%', ha='center', va='bottom',
                    fontsize=16)

    # Set the general title for the figure
    # fig.suptitle('Completeness Results', fontsize=20, va='bottom')

    # Adjust the space between subplots
    plt.subplots_adjust(hspace=0.3, top=0.95)

    # Show the plot
    plt.show()



def age_sex_statistics():
    file_path = '/home/soroosh/Dropbox/Main files/Courses/Papers/RadioRAG/RSNA-2-RRGQA.csv'

    data = pd.read_csv(file_path)

    # Calculating age statistics
    median_age = data['age'].median()
    mean_age = data['age'].mean()
    std_dev_age = data['age'].std()
    age_range = (data['age'].min(), data['age'].max())

    # Counting total rows, and gender distribution
    total_rows = data.shape[0]
    total_female = data[data['gender'] == 'F'].shape[0]
    percentage_female = (total_female / total_rows) * 100
    total_male = data[data['gender'] == 'M'].shape[0]
    percentage_male = (total_male / total_rows) * 100

    # Output results
    print(f"Median Age: {median_age}")
    print(f"Mean Age ± SD: {mean_age:.0f} ± {std_dev_age:.0f}")
    print(f"Age Range: {age_range}")

    print(f"Total Rows: {total_rows}")
    print(f"Total Female: {total_female}, Percentage of Females: {percentage_female:.0f}%")
    print(f"Total Male: {total_male}, Percentage of Males: {percentage_male:.0f}%")


if __name__ == '__main__':
    # question = 'I see a lesion in an MRI of the liver that is slightly hyperintense on T2 and hypointense on T1 relative to the surrounding liver parenchyma. The lesion shows heterogenous arterial enhancement and a washout in the venous phase. The lesion shows a central scar on T2w imaging. What is the most likely diagnosis?'
    # question = 'I see prominent endplate densities at multiple contiguous vertebral levels on a sagittal X-ray of the spine and a well-defined lesion of the sixth rib on a chest X-ray. What is the most likely underlying condition?'
    # question = 'After application of contrast agent into a percutaneous transhepatic biliary drainage, portal vein branches distal to the biliary entry of the drainage show contrast enhancement. What is the most likely diagnosis?'
    # question = 'I see densily sclerotic endplates in a sagittal X-ray of the spine of a 14 year old patient. What is the most likely diagnosis?'
    # question = 'I see mixed opacified and unopacified blood in the IVC at and cranial of the renal veins after on a abdominal CT scan at an early contrast phase after i.v. contrast application. The infrarenal vena cava appears mostly unopacified. What is the most likely diagnosis?'
    # question = 'I see a synovial mass on a knee MRI. The mass is T1 and T2 hyperintense. There is a concomitant joint effusion. What is the most likely diagnosis?'



    # question = "I see an Axial CT with IV contrast of the bilateral lower extremity's showing slippage of the right medial head gastrocnemius leading to arterial compression. Note comparison to a normal axial cross section of the left lower extremity displaying normal positioning and anatomy of the left medial head gastrocnemius without arterial compression as we can visibly see contrast in the popliteal artery. What is the most likely diagnosis?"
    # question = "64-year-old male presents with a right breast palpable abnormality that was first noticed around 2 years ago. Patient denies any significant size change since then. Patient denies history of cancer, trauma, or family history of breast cancer. CC and MLO views of the right breast diagnostic mammogram show two adjacent focal asymmetries, corresponding to the area of palpable abnormality in the upper outer quadrant at anterior depth, denoted by a skin BB marker. A second BB marker was placed inferiorly to mark the nipple. Also seen are skin mole markers on CC and MLO views. Ultrasound guided core needle biopsy yielded five pale, pink-tan cylindrical tissues, measuring 0.3 x 0.1 cm to 1.8 x 0.2 cm. The morphologic features of the tissue samples were overall bland with no evidence of atypia or higher grade features. Immunohistochemical studies were positive for CD34 and Ki-67 of 2%-3%. What is the most likely diagnosis?"
    # question = "34-year old female at high lifetime risk of developing breast malignancy secondary to BRIP1 genetic mutation and prior mantle radiation at age 14 for Hodgkin's lymphoma, presented for high risk screening breast MRI. She reported no prior history of breast surgery or breast and chest wall trauma. Axial T1-weighted, fat-saturated, and post-contrast image demonstrates a 0.7 cm irregular enhancing mass in the upper inner left breast. This lesion is new compared with prior screening breast MRI. H&E stain shows long sweeping fascicles of uniform spindle cells with elongated nuclei, eosinophilic cytoplasm and indistinct cell borders infiltrating the breast stroma and adipose tissue. IHC stain for Beta catenin shows nuclear staining of the tumor cellsWhat is the most likely diagnosis?"
    question = "49-year-old woman with a history of stage IV chronic kidney disease presented for a routine pre-renal transplant CT chest, abdomen, and pelvis to evaluate for arterial calcifications. Additional history includes multiple seizures (now on Keppra), renal cysts, angiomyolipomas of the liver,  and renal cell carcinoma status post partial right nephrectomy. History prompted consultation with the referring clinician for presence of a syndromic condition. Referring physician and documentation associated with prior imaging confirmed diagnosis of Tuberous Sclerosis Complex (TSC). Axial non-contrast CT image through the chest (lung window) demonstrates sub-centimeter ground-glass nodules in the right upper lobe. What is the most likely diagnosis?"

    # simplified_online_rag(question="What does malignant mean?")
    # radiopaedia_url_finder(keywords=['biconvex structure', ' left frontotemporal region', ' non-contrast CT', ' trauma'])

    # keywords = keyword_extractor(query=q3)
    # pdb.set_trace()
    # print(keywords)
    # main_rag_single(question=question, llm_name="gpt-3.5-turbo", llm_temperature=0,
    #                 embedding_func=HuggingFaceEmbeddings(), chunk_size=1000, chunk_overlap=200)

    # main_rag_single_fusion(question=question, llm_name="gpt-3.5-turbo", llm_temperature=0,
    #                 embedding_func=HuggingFaceEmbeddings(), chunk_size=1000, chunk_overlap=200)

    # main_rag_single(question=question, llm_name=llm_name, llm_temperature=0, chunk_size=1000, chunk_overlap=200)


    llm_name="gpt-3.5-turbo"
    # llm_name="gpt-4"

    csv_path = 'RSNA-CCA-QA_temp.csv'
    # csv_path = 'RSNA-CCA-QA_Soroosh.csv'
    # csv_path = 'RSNA-2-RRGQA.csv'

    # main_rag(csv_path=csv_path, llm_name=llm_name, llm_temperature=0, chunk_size=1000, chunk_overlap=250)

    # evaluation_pvalues('RadioQA')
    # evaluation_pvalues('RSNA')
    # per_subspecialty_evaluation('RSNA')
    # subspecialty_statistics()
    evaluation_boxpltos()
    # completeness_plots()
    # factuality_plots()
    # age_sex_statistics()