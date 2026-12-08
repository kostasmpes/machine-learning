#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
from sklearn.model_selection import RepeatedKFold
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
import pandas as pd


# In[2]:


data = load_wine()


# In[3]:


X= data.data
y= data.target
rkf = RepeatedKFold(n_splits=10, n_repeats=10)
rkf.get_n_splits(X, y)
print(rkf)


# In[5]:


estimator_range = [2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]
scores =[]
scores_KNN =[]
scores_DT =[]
score = 0
sc_m = []
sc_m_KNN = []
sc_m_DT = []
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.ensemble import BaggingClassifier
for j in range (2,21,1):
    mean = 0
    for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
        X_train = X[train_index]
        y_train = y[train_index]
        X_test = X[test_index]
        y_test = y[test_index]
        sc = StandardScaler().fit(X_train)
        X_train_sc = sc.transform(X_train)
        X_test_sc = sc.transform(X_test)
        clf = BaggingClassifier(base_estimator=SVC(C=1.0, kernel='linear'),n_estimators=j,max_features=0.5, max_samples=1.0,bootstrap_features=False,bootstrap=False).fit(X_train_sc, y_train)
        y_pred_bagging_SVC = clf.predict(X_test_sc)
        acc = accuracy_score(y_test, y_pred_bagging_SVC)
        scores.append(acc)
        clf_KNN = BaggingClassifier(base_estimator=KNeighborsClassifier(n_neighbors=1),n_estimators=j,max_features=0.5, max_samples=1.0,bootstrap_features=False,bootstrap=False).fit(X_train_sc, y_train)
        y_pred_bagging_KNN = clf_KNN.predict(X_test_sc)
        acc_KNN = accuracy_score(y_test, y_pred_bagging_KNN)
        scores_KNN.append(acc_KNN)
        clf_DT = BaggingClassifier(base_estimator=DecisionTreeClassifier(criterion='entropy'),n_estimators=j,max_features=0.5, max_samples=1.0,bootstrap_features=False,bootstrap=False).fit(X_train_sc, y_train)
        y_pred_bagging_DT = clf_DT.predict(X_test_sc)
        acc_DT = accuracy_score(y_test, y_pred_bagging_DT)
        scores_DT.append(acc_DT)
    sc_mean=np.mean(scores)
    print("For Estimator SVC :",j,"Accuracy is :",sc_mean)
    sc_m.append(sc_mean)
    sc_mean_KNN=np.mean(scores_KNN)
    print("For Estimator KNN :",j,"Accuracy is :",sc_mean_KNN)
    sc_m_KNN.append(sc_mean_KNN)
    sc_mean_DT=np.mean(scores_DT)
    print("For Estimator DT :",j,"Accuracy is :",sc_mean_DT)
    sc_m_DT.append(sc_mean_DT)
    


# In[6]:


import matplotlib.pyplot as plt
plt.figure(figsize=(9,6))
plt.plot(estimator_range,sc_m_KNN ,color='red',markersize=10,label='KNN')
plt.plot(estimator_range,sc_m ,color='green',markersize=10,label='SVC')
plt.plot(estimator_range,sc_m_DT ,color='blue',markersize=10,label='CART')
plt.xlabel("n_estimators", fontsize = 18)
plt.ylabel("score", fontsize = 18)
plt.title("Score in Bagging for Wine Dataset")
plt.legend(['Bagging KNN','Bagging SVC','Bagging CART'])
plt.show()


# In[7]:


from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()
X= data.data
y= data.target
rkf = RepeatedKFold(n_splits=10, n_repeats=10)
rkf.get_n_splits(X, y)
print(rkf)


# In[8]:


data.target_names


# In[9]:


estimator_range = [2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]
scores =[]
scores_KNN =[]
scores_DT =[]
score = 0
sc_m = []
sc_m_KNN = []
sc_m_DT = []
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.ensemble import BaggingClassifier
for j in range (2,21,1):
    mean = 0
    for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
        X_train = X[train_index]
        y_train = y[train_index]
        X_test = X[test_index]
        y_test = y[test_index]
        sc = StandardScaler().fit(X_train)
        X_train_sc = sc.transform(X_train)
        X_test_sc = sc.transform(X_test)
        clf = BaggingClassifier(base_estimator=SVC(C=1.0, kernel='linear'),n_estimators=j,max_features=0.5, max_samples=1.0,bootstrap_features=False,bootstrap=False).fit(X_train_sc, y_train)
        y_pred_bagging_SVC = clf.predict(X_test_sc)
        clf_KNN = BaggingClassifier(base_estimator=KNeighborsClassifier(n_neighbors=1),n_estimators=j,max_features=0.5, max_samples=1.0,bootstrap_features=False,bootstrap=False).fit(X_train_sc, y_train)
        y_pred_bagging_KNN = clf_KNN.predict(X_test_sc)
        clf_DT = BaggingClassifier(base_estimator=DecisionTreeClassifier(criterion='entropy'),n_estimators=j,max_features=0.5, max_samples=1.0,bootstrap_features=False,bootstrap=False).fit(X_train_sc, y_train)
        y_pred_bagging_DT = clf_DT.predict(X_test_sc)
    acc = accuracy_score(y_test, y_pred_bagging_SVC)
    scores.append(acc)
    sc_mean=np.mean(scores)
    print("For Estimator SVC :",j,"Accuracy is :",sc_mean)
    sc_m.append(sc_mean)
    acc_KNN = accuracy_score(y_test, y_pred_bagging_KNN)
    scores_KNN.append(acc_KNN)
    sc_mean_KNN=np.mean(scores_KNN)
    print("For Estimator KNN :",j,"Accuracy is :",sc_mean_KNN)
    sc_m_KNN.append(sc_mean_KNN)
    acc_DT = accuracy_score(y_test, y_pred_bagging_DT)
    scores_DT.append(acc_DT)
    sc_mean_DT=np.mean(scores_DT)
    print("For Estimator DT :",j,"Accuracy is :",sc_mean_DT)
    sc_m_DT.append(sc_mean_DT)
    


# In[10]:


plt.figure(figsize=(9,6))
plt.plot(estimator_range,sc_m_KNN ,color='red',markersize=10,label='KNN')
plt.plot(estimator_range,sc_m ,color='green',markersize=10,label='SVC')
plt.plot(estimator_range,sc_m_DT ,color='blue',markersize=10,label='CART')
plt.xlabel("n_estimators", fontsize = 18)
plt.ylabel("score", fontsize = 18)
plt.title("Score in Bagging for breast_cancer Dataset")
plt.legend(['Bagging KNN','Bagging SVC','Bagging CART'])
plt.show()


# In[11]:


from sklearn.datasets import load_digits
digits = load_digits()

X= digits.data
y= digits.target
rkf = RepeatedKFold(n_splits=10, n_repeats=10)
rkf.get_n_splits(X, y)
print(rkf)


# In[12]:


digits.target_names


# In[13]:


estimator_range = [2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]
scores =[]
scores_KNN =[]
scores_DT =[]
score = 0
sc_m = []
sc_m_KNN = []
sc_m_DT = []
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.ensemble import BaggingClassifier
for j in range (2,21,1):
    mean = 0
    for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
        X_train = X[train_index]
        y_train = y[train_index]
        X_test = X[test_index]
        y_test = y[test_index]
        sc = StandardScaler().fit(X_train)
        X_train_sc = sc.transform(X_train)
        X_test_sc = sc.transform(X_test)
        clf = BaggingClassifier(base_estimator=SVC(C=1.0, kernel='linear'),n_estimators=j,max_features=0.5, max_samples=1.0,bootstrap_features=False,bootstrap=False).fit(X_train_sc, y_train)
        y_pred_bagging_SVC = clf.predict(X_test_sc)
        clf_KNN = BaggingClassifier(base_estimator=KNeighborsClassifier(n_neighbors=1),n_estimators=j,max_features=0.5, max_samples=1.0,bootstrap_features=False,bootstrap=False).fit(X_train_sc, y_train)
        y_pred_bagging_KNN = clf_KNN.predict(X_test_sc)
        clf_DT = BaggingClassifier(base_estimator=DecisionTreeClassifier(criterion='entropy'),n_estimators=j,max_features=0.5, max_samples=1.0,bootstrap_features=False,bootstrap=False).fit(X_train_sc, y_train)
        y_pred_bagging_DT = clf_DT.predict(X_test_sc)
    acc = accuracy_score(y_test, y_pred_bagging_SVC)
    scores.append(acc)
    sc_mean=np.mean(scores)
    print("For Estimator SVC :",j,"Accuracy is :",sc_mean)
    sc_m.append(sc_mean)
    acc_KNN = accuracy_score(y_test, y_pred_bagging_KNN)
    scores_KNN.append(acc_KNN)
    sc_mean_KNN=np.mean(scores_KNN)
    print("For Estimator KNN :",j,"Accuracy is :",sc_mean_KNN)
    sc_m_KNN.append(sc_mean_KNN)
    acc_DT = accuracy_score(y_test, y_pred_bagging_DT)
    scores_DT.append(acc_DT)
    sc_mean_DT=np.mean(scores_DT)
    print("For Estimator DT :",j,"Accuracy is :",sc_mean_DT)
    sc_m_DT.append(sc_mean_DT)
    


# In[14]:


plt.figure(figsize=(9,6))
plt.plot(estimator_range,sc_m_KNN ,color='red',markersize=10,label='KNN')
plt.plot(estimator_range,sc_m ,color='green',markersize=10,label='SVC')
plt.plot(estimator_range,sc_m_DT ,color='blue',markersize=10,label='CART')
plt.xlabel("n_estimators", fontsize = 18)
plt.ylabel("score", fontsize = 18)
plt.title("Score in Bagging for Digit Dataset")
plt.legend(['Bagging KNN','Bagging SVC','Bagging CART'])
plt.show()


# In[ ]:




