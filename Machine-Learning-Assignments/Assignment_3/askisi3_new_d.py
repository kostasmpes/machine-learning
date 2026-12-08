#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import tarfile
import numpy as np
import pandas as pd


# In[2]:


# extract tar file as my_folder.
my_tar = tarfile.open('PU123ACorpora.tar.gz')
my_tar.extractall('./my_folder') # specify which folder to extract to
my_tar.close()


# In[3]:


directory = './my_folder'


# In[4]:


my_list = ['./my_folder\pu_corpora_public\pu1\part1','./my_folder\pu_corpora_public\pu1\part2','./my_folder\pu_corpora_public\pu1\part3','./my_folder\pu_corpora_public\pu1\part4','./my_folder\pu_corpora_public\pu1\part5','./my_folder\pu_corpora_public\pu1\part6','./my_folder\pu_corpora_public\pu1\part7','./my_folder\pu_corpora_public\pu1\part8','./my_folder\pu_corpora_public\pu1\part9','./my_folder\pu_corpora_public\pu1\part10']


# In[5]:


from sklearn.model_selection import cross_validate
from sklearn.model_selection import train_test_split
from sklearn.model_selection import KFold


# In[6]:


kf = KFold(n_splits=10)
for train_index, test_index in kf.split(my_list):
    list_part1=[]
    for i in train_index:
        list_part1.append(my_list[i])
    print(list_part1)


# In[7]:


for train_index, test_index in kf.split(my_list):
    list_part=[]
    for i in test_index:
        list_part.append(my_list[i])
    print(list_part)


# In[8]:


from sklearn.feature_extraction.text import CountVectorizer
kf = KFold(n_splits=10)
vect = CountVectorizer()
for train_index, test_index in kf.split(my_list):
    for i in train_index:
        for filename in (os.listdir(my_list[i])):
            f = os.path.join(my_list[i], filename)
            if os.path.isfile(f):
                file = open(f)
                x=file.read()
                vect.fit([x])
        simple_train=vect.transform([x]) 


# In[9]:


kf = KFold(n_splits=10)
y1=[]
vect = CountVectorizer()
for train_index, test_index in kf.split(my_list):
    for i in test_index:
        for filename in (os.listdir(my_list[i])):
            f = os.path.join(my_list[i], filename)
            if os.path.isfile(f):
                file = open(f)
                x1=file.read()
                if ("spmsg" in filename):
                    df = pd.DataFrame([
                    {  "Message": x1,"file": filename},])
                    print(df)
                    df_x1=df["Message"].str.lower()
                    df_y1=df["file"].str.lower()
                    vect.fit(df_x1)
                    y1.append(df_y1)
                else:
                    df = pd.DataFrame([
                    {  "Message": x1,"file": filename},])
                    print(df)
                    df_x1=df["Message"].str.lower()
                    df_y1=df["file"].str.lower()
                    y1.append(df_y1)
                vect.fit(df_x1)
        simple_test=vect.transform(df_x1)


# In[31]:


from sklearn.naive_bayes import MultinomialNB
import nltk
nltk.download('punkt')
mnb = MultinomialNB()
from sklearn.model_selection import train_test_split
kf = KFold(n_splits=10)
vect = CountVectorizer()
list_pred=[]
simple_train=[]
spam_recall=0
c1_count=0
spam=0
legit=0
c_legit=0
for train_index, test_index in kf.split(my_list):
    for i in train_index:
        for filename in (os.listdir(my_list[i])):
            f = os.path.join(my_list[i], filename)
            if os.path.isfile(f):
                file = open(f)
                x=file.read()
                #bigrams = [b for l in x for b in zip(l.split(" ")[:-1], l.split(" ")[1:])]
                #print("Bigrams",bigrams)
                #y=x.split()
                if ("spmsg" in filename):
                    df = pd.DataFrame([
                    {  "Message": x,"file": "SPAM"},])
                    #print(df)
                    df_x=df["Message"].str.lower()
                    df_y=df["file"].str.lower()
                    #bigrams = [b for l in df_x for b in zip(l.split(" ")[:-1], l.split(" ")[1:])]
                    #print("Bigrams",bigrams)
                    k1=nltk.word_tokenize(x)
                    vect.fit(k1)
                else:
                    df = pd.DataFrame([
                    {  "Message": x,"file": "LEGIT"},])
                    #print(df)
                    df_x=df["Message"].str.lower()
                    df_y=df["file"].str.lower()
                    #bigrams = [b for l in df_x for b in zip(l.split(" ")[:-1], l.split(" ")[1:])]
                    #print("Bigrams",bigrams)
                    k1=nltk.word_tokenize(x)
                    vect.fit(k1)
        simple_train=vect.transform(k1)
        mnb.fit(simple_train,df_y)
        #pred = mnb.predict(simple_train)
        list_pred.append(mnb.predict(simple_train))
        #print(mnb.predict(simple_train))
        #print(len(list_pred))
        print("Actual :",y1[i].values,"Predicted :",(mnb.predict(simple_train)))
        c1 = mnb.predict(simple_train)
        print(y1[i].values)
        if (c1 == "spam"):
            c1_count = c1_count+1
        #print("c1",c1_count)
        if ((c1 =="spam") and (any("spmsg" in sub for sub in y1[i].values))):
            spam_recall = spam_recall +1
        #print("spam recall",spam_recall)
        if (any("spmsg" in sub for sub in y1[i].values)):
            spam=spam+1
        #print("Spam",spam)
        if (c1 =="legit"):
            c_legit = c_legit+1
        #print("Legit",c_legit)
        if ((c1 =="legit") and (any("legit" in sub for sub in y1[i].values))):
            legit = legit+1
        #print("True legit",legit)
print("Spam recall for Part 1 test set is :",(spam_recall/spam)*100,"%")
print("Spam precison for Part 1 test set is :",(spam_recall/c1_count)*100,"%")
print("Specificity for part 1 test set is :",(legit/c_legit)*100,"%")


# In[ ]:




