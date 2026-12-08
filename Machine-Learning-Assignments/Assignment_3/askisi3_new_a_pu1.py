#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import tarfile
import numpy as np
from collections import Counter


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
    list_part=[]
    for i in train_index:
        list_part.append(my_list[i])
    print(list_part)


# In[7]:


for train_index, test_index in kf.split(my_list):
    list_part=[]
    for i in test_index:
        list_part.append(my_list[i])
    print(list_part)


# In[8]:


kf = KFold(n_splits=10)
sum1=0
count_legit=0
count_spam=0
count_filename = 0
for train_index, test_index in kf.split(my_list):
    list_part=[]
    for i in train_index:
        list_part.append(my_list[i])
        for filename in (os.listdir(my_list[i])):
            f = os.path.join(my_list[i], filename)
            if os.path.isfile(f):
                file = open(f)
                x=file.read()
                y=x.split()
                #print(y)
                counter = Counter(y)
                #print("Counter ",counter)
                count=sum(counter.values())
                #print("Sum:",count)
                sum1=sum1 + count
            #print(filename)
            count_filename = count_filename+1
            if ("spmsg" in filename):
                #print("MESSENGE IS SPAM")
                count_spam = count_spam+1
            else:
                #print("MESSENGE IS LEGIT")
                count_legit = count_legit+1
            #print("Sum is :",sum1)
        #print(list_file)
        #print(sum1)
                
    #print(list_part)


# In[9]:


print("Count spam is ",count_spam)
print("count legit is :",count_legit)
print("All files are :", count_filename)


# In[10]:


# calculate percentage p(c)
print("Persentage p(c) for spam ",(count_spam/count_filename)*100,"%")
print("Persentage p(c) for legit ",(count_legit/count_filename)*100,"%")
p_spam=(count_spam/count_filename)*100
p_legit=(count_legit/count_filename)*100


# In[11]:


print("To plithos twn lexewn einai : ",sum1)


# In[35]:


kf = KFold(n_splits=10)
sum_test=0
count_legit_test=0
count_spam_test=0
count_filename_test = 0
for train_index, test_index in kf.split(my_list):
    list_part_test=[]
    for i in test_index:
        list_part_test.append(my_list[i])
        for filename in (os.listdir(my_list[i])):
            f = os.path.join(my_list[i], filename)
            if os.path.isfile(f):
                file = open(f)
                x=file.read()
                y=x.split()
                #print(y)
                counter = Counter(y)
                #print("Counter ",counter)
                count=sum(counter.values())
                #print("Sum:",count)
                sum_test=sum_test + count
            #print(filename)
            count_filename_test = count_filename_test+1
            if ("spmsg" in filename):
                #print("MESSENGE IS SPAM")
                count_spam_test = count_spam_test+1
            else:
                #print("MESSENGE IS LEGIT")
                count_legit_test = count_legit_test+1
            #print("Sum is :",sum1)
        #print(list_file)
        #print(sum1)
                
    #print(list_part)


# In[37]:


print("Count test set spam is ",count_spam_test)
print("count test set legit is :",count_legit_test)
print("All files test set are :", count_filename_test)


# In[12]:


kf = KFold(n_splits=10)
sum_spam=0
sum_legit=0
for train_index, test_index in kf.split(my_list):
    list_part=[]
    for i in train_index:
        list_part.append(my_list[i])
        for filename in (os.listdir(my_list[i])):
            f = os.path.join(my_list[i], filename)
            if os.path.isfile(f):
                file = open(f)
                x=file.read()
                y=x.split()
            #print(filename)
            count_filename = count_filename+1
            if ("spmsg" in filename):
                #print("MESSAGE IS SPAM")
               # print(y)
                counter = Counter(y)
                #print("Counter ",counter)
                count=sum(counter.values())
                #print("Sum:",count)
                sum_spam=sum_spam + count
                #print("Sum spam message is",sum_spam)
                count_spam = count_spam+1
            else:
                #print("MESSAGE IS LEGIT")
                #print(y)
                counter = Counter(y)
                #print("Counter ",counter)
                count=sum(counter.values())
                #print("Sum:",count)
                sum_legit=sum_legit + count
                #print("Sum legit message is",sum_legit)
                count_legit = count_legit+1
            #print("Sum is :",sum1)
        #print(list_file)
        #print(sum1)


# In[13]:


print("All words of spam messanges are :",sum_spam)

print("All words of legit messanges are :",sum_legit)


# In[14]:


kf = KFold(n_splits=10)
i=0 
count_legit=0
count_spam=0
count_filename = 0
list_spam=[]
list_legit=[]
for train_index, test_index in kf.split(my_list):
    for i in train_index:
        for filename in (os.listdir(my_list[i])):
            f = os.path.join(my_list[i], filename)
            if os.path.isfile(f):
                #print(f)
                if ("spmsg" in filename):
                    #print("MESSENGE IS SPAM")
                    count_spam = count_spam+1
                    file = open(f)
                    x=file.read()
                    y=x.split()
                    list_spam.append(y)
                    #print("Filename is :",filename)
                else:
                    #print("MESSENGE IS LEGIT")
                    count_legit = count_legit+1
                    file = open(f)
                    k1=file.read()
                    k=k1.split()
                    list_legit.append(k)
                    #print("Filename is :",filename)
            
        i=i+1


# In[15]:


flat_list_spam=[]
for element1 in list_spam:
    if type(element1) is list:
        for item1 in element1:
            flat_list_spam.append(item1)
    else:
        flat_list_spam.append(element1)


# In[16]:


new_list_spam = []
[new_list_spam.append(item1) for item1 in flat_list_spam if item1 not in new_list_spam]

#print(new_list_spam)
print("Len new_list_spam is :",len(new_list_spam))


# In[17]:


flat_list_legit=[]
for element in list_legit:
    if type(element) is list:
        for item in element:
            flat_list_legit.append(item)
    else:
        flat_list_legit.append(element)


# In[18]:


new_list_legit = []
[new_list_legit.append(item) for item in flat_list_legit if item not in new_list_legit]

#print(new_list_legit)
print("Len new_list_legit is :",len(new_list_legit))


# In[19]:


#without duplicates 
print("Legit Messanges are :",len(new_list_legit))
print("Spam Messanges are :",len(new_list_spam))


# In[20]:


kf = KFold(n_splits=10)
i=0 
list_allmessage=[]
for train_index, test_index in kf.split(my_list):
    for i in train_index:
        for filename in (os.listdir(my_list[i])):
            f = os.path.join(my_list[i], filename)
            if os.path.isfile(f):
                file = open(f)
                x=file.read()
                y=x.split()
                #print(y)
                #print("Filename is :",filename)
                list_allmessage.append(y)
         
        i=i+1


# In[21]:


flat_list_allmessage=[]
for element2 in list_allmessage:
    if type(element2) is list:
        for item2 in element2:
            flat_list_allmessage.append(item2)
    else:
        flat_list_allmessage.append(element2)


# In[22]:


new_list_allmessage = []
[new_list_allmessage.append(item2) for item2 in flat_list_allmessage if item2 not in new_list_allmessage]

print(new_list_allmessage)


# In[23]:


print("Len all message is :",len(new_list_allmessage))


# In[24]:


c1=Counter(flat_list_legit)
# LEGIT 
c1.items()
#c1.keys()
#c1.values()


# In[25]:


list_keys=[]
key = c1.keys()
for i in key:
    list_keys.append(i)
    #print(i)


# In[26]:


list_values=[]
values = c1.values()
for j in values:
    list_values.append(j)
    #print(j)


# In[27]:


# C = Legit messages.
for train_index, test_index in kf.split(my_list):
        for i in test_index:
            for i in range(len(list_values)):
                print("Word:",list_keys[i],"exist in legit messages :",list_values[i],"times")
                #calculate percetange p(w|c) for legit messages
                print("Persetange P(w|c) is: ",(((list_values[i])+1)/(sum_legit+len(new_list_allmessage)))*100,"%")


# In[28]:


c2=Counter(flat_list_spam)
# SPAM 
c2.items()
#c2.keys()
#c2.values()


# In[29]:


list_keys_spam=[]
key2 = c2.keys()
for i in key2:
    list_keys_spam.append(i)
    #print(i)


# In[30]:


list_values_spam=[]
values2 = c2.values()
for j in values2:
    list_values_spam.append(j)
    #print(j)


# In[42]:


# C = SPAM messages.
import math
dictionary={}
list_posi=[]
for i in range(len(list_values_spam)):
    #print("Word:",list_keys_spam[i],"exist in spam messages :",list_values_spam[i],"times")
    #calculate percetange p(w|c) for spam messages.
    posi=(((list_values_spam[i])+1)/((sum_spam)+len(new_list_allmessage)))*100
    #print("Percetange P(w|c) is: ",(((list_values_spam[i])+1)/((sum_spam)+len(new_list_allmessage)))*100,"%")
    dictionary[list_keys_spam[i]] = posi
    print("Spam Word is",{list_keys_spam[i]},"P(w|c) is",{posi})
    list_posi.append(posi)
    
# C = Legit messages.
dict1={}
list_posi1=[]
for i in range(len(list_values)):
    #print("Word:",list_keys[i],"exist in legit messages :",list_values[i],"times")
    #calculate percetange p(w|c) for legit messages
    posi1=(((list_values[i])+1)/(sum_legit+len(new_list_allmessage)))*100
    #print("Persetange P(w|c) is: ",(((list_values[i])+1)/(sum_legit+len(new_list_allmessage)))*100,"%")
    dict1[list_keys[i]] = posi1
    print("Legit Word is",{list_keys[i]},"P(w|c) is",{posi1})
    list_posi1.append(posi1)
# spam recall    
kf = KFold(n_splits=10)
list_file=[]
counter_correct_spam=0
for train_index, test_index in kf.split(my_list):
        for i in test_index:
            for filename in (os.listdir(my_list[i])):
                f = os.path.join(my_list[i], filename)
                if os.path.isfile(f):
                    if ("spmsg" in filename):
                        file = open(f)
                        x=file.read()
                        y=x.split()
                        print(filename)
                        dictionary1={}
                        dict2={}
                        sum_probability_spam=0
                        sum_probability_legit=0
                        
                        for j in range(len(y)):
                            dictionary1[y[j]]=list_posi
                            dict2[y[j]]=list_posi1
                            if ((y[j] in dictionary1) and ((dictionary.get(y[j]) is not None))):
                                #print("y[j]",y[j])
                                #print("Value",dictionary.get(y[j]))
                                sum_probability_spam=sum_probability_spam+dictionary.get(y[j])
                            if (y[j] in dict2) and (dict1.get(y[j]) is not None):
                                #print("y[j]",y[j])
                                #print("Value",dict1.get(y[j]))
                                sum_probability_legit=sum_probability_legit+dict1.get(y[j])
                        #print("Filename is:",filename,"Sum p(w|c) is:",sum_probability_legit)
                        #print("Filename is:",filename,"Sum p(w|c) is:",sum_probability_spam)
                        print("Filename is:",filename,"Score(t,Spam) is:",math.log10(p_spam)+math.log10(sum_probability_spam))
                        score_spam = math.log10(p_spam)+math.log10(sum_probability_spam)
                        score_legit = math.log10(p_legit)+math.log10(sum_probability_legit)
                        print("Filename is:",filename,"Score(t,Legit) is:",math.log10(p_legit)+math.log10(sum_probability_legit))
                        print("File is SPAM " if score_spam>score_legit else "File is LEGIT")
                        if score_spam>score_legit:
                            counter_correct_spam=counter_correct_spam+1
                        print("Counter of correct spam file is :",counter_correct_spam)
                        score_legit=0
                        score_spam=0
                        sum_probability_spam=0
                        sum_probability_legit=0
print("Spam recall is: ",(counter_correct_spam/count_spam_test)*100,"%")
correct_spam=counter_correct_spam
                        

                      


# In[41]:


#spam precision
counter_correct_spam=0
for train_index, test_index in kf.split(my_list):
        for i in test_index:
            for filename in (os.listdir(my_list[i])):
                f = os.path.join(my_list[i], filename)
                if os.path.isfile(f):
                        file = open(f)
                        x=file.read()
                        y=x.split()
                        print(filename)
                        dictionary1={}
                        dict2={}
                        sum_probability_spam=0
                        sum_probability_legit=0
                        
                        for j in range(len(y)):
                            dictionary1[y[j]]=list_posi
                            dict2[y[j]]=list_posi1
                            if ((y[j] in dictionary1) and ((dictionary.get(y[j]) is not None))):
                                #print("y[j]",y[j])
                                #print("Value",dictionary.get(y[j]))
                                sum_probability_spam=sum_probability_spam+dictionary.get(y[j])
                            if (y[j] in dict2) and (dict1.get(y[j]) is not None):
                                #print("y[j]",y[j])
                                #print("Value",dict1.get(y[j]))
                                sum_probability_legit=sum_probability_legit+dict1.get(y[j])
                        #print("Filename is:",filename,"Sum p(w|c) is:",sum_probability_legit)
                        #print("Filename is:",filename,"Sum p(w|c) is:",sum_probability_spam)
                        print("Filename is:",filename,"Score(t,Spam) is:",math.log10(p_spam)+math.log10(sum_probability_spam))
                        score_spam = math.log10(p_spam)+math.log10(sum_probability_spam)
                        score_legit = math.log10(p_legit)+math.log10(sum_probability_legit)
                        print("Filename is:",filename,"Score(t,Legit) is:",math.log10(p_legit)+math.log10(sum_probability_legit))
                        print("File is SPAM " if score_spam>score_legit else "File is LEGIT")
                        if score_spam>score_legit:
                            counter_correct_spam=counter_correct_spam+1
                        print("Counter of correct spam file is :",counter_correct_spam)
                        score_legit=0
                        score_spam=0
                        sum_probability_spam=0
                        sum_probability_legit=0
                        recognise_spam=counter_correct_spam
print("Spam precision is: ",(correct_spam/recognise_spam)*100,"%")
                        

                      
                        


# In[40]:


#Specificity
counter_correct_legit=0
for train_index, test_index in kf.split(my_list):
        for i in test_index:
            for filename in (os.listdir(my_list[i])):
                f = os.path.join(my_list[i], filename)
                if os.path.isfile(f):
                    if ("legit" in filename):
                        file = open(f)
                        x=file.read()
                        y=x.split()
                        print(filename)
                        dictionary1={}
                        dict2={}
                        sum_probability_spam=0
                        sum_probability_legit=0
                        
                        for j in range(len(y)):
                            dictionary1[y[j]]=list_posi
                            dict2[y[j]]=list_posi1
                            if ((y[j] in dictionary1) and ((dictionary.get(y[j]) is not None))):
                                #print("y[j]",y[j])
                                #print("Value",dictionary.get(y[j]))
                                sum_probability_spam=sum_probability_spam+dictionary.get(y[j])
                            if (y[j] in dict2) and (dict1.get(y[j]) is not None):
                                #print("y[j]",y[j])
                                #print("Value",dict1.get(y[j]))
                                sum_probability_legit=sum_probability_legit+dict1.get(y[j])
                        #print("Filename is:",filename,"Sum p(w|c) is:",sum_probability_legit)
                        #print("Filename is:",filename,"Sum p(w|c) is:",sum_probability_spam)
                        print("Filename is:",filename,"Score(t,Spam) is:",math.log10(p_spam)+math.log10(sum_probability_spam))
                        score_spam = math.log10(p_spam)+math.log10(sum_probability_spam)
                        score_legit = math.log10(p_legit)+math.log10(sum_probability_legit)
                        print("Filename is:",filename,"Score(t,Legit) is:",math.log10(p_legit)+math.log10(sum_probability_legit))
                        print("File is LEGIT " if score_spam<score_legit else "File is SPAM")
                        if score_spam<score_legit:
                            counter_correct_legit=counter_correct_legit+1
                        print("Counter of correct legit file is :",counter_correct_legit)
                        score_legit=0
                        score_spam=0
                        sum_probability_spam=0
                        sum_probability_legit=0
print("Specificity LEGIT is: ",(counter_correct_legit/count_legit_test)*100,"%")


# In[ ]:




