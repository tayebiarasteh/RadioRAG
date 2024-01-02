"""
Created on Jan 2, 2024.
evaluation_medrag.py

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

    evaluation_metrics('/home/soroosh/Documents/Repositories/medrag/FirstAid2023_rag_results_test.csv')
    # evaluation_metrics('/home/soroosh/Documents/Repositories/medrag/normal_results_test.csv')
