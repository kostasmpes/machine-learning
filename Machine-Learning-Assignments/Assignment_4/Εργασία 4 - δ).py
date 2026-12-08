#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
from sklearn.model_selection import RepeatedKFold
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import StackingClassifier
from sklearn.metrics import accuracy_score


# In[2]:


data = load_wine()
X= data.data
y= data.target
rkf = RepeatedKFold(n_splits=10, n_repeats=10)
rkf.get_n_splits(X, y)
print(rkf)


# In[9]:


scores_Rf = []
mean_RF = []
scores_SVC=[]
mean_SVC=[]
scores_KNN=[]
mean_KNN=[]
scores_CART=[]
mean_CART=[]
mean_SC=[]
scores_SC=[]
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    forest = RandomForestClassifier(n_estimators=100)
    svc = SVC(C=1.0,kernel = 'linear')
    knn = KNeighborsClassifier (n_neighbors = 1)
    cart = DecisionTreeClassifier (criterion='entropy')
    lr = LogisticRegression()
    estimators = [('rf', forest),('knn', knn),('svc',svc),('DT',cart)]
    final = StackingClassifier(estimators=estimators, final_estimator=LogisticRegression())
    sclf = StackingClassifier(estimators=estimators,final_estimator=final)
    # Forest
    forest.fit(X_train_sc, y_train)
    pred_forest = forest.predict(X_test_sc)
    acc_forest=accuracy_score(y_test,pred_forest)
    scores_Rf.append(acc_forest)
    #SVC
    svc.fit(X_train_sc, y_train)
    pred_svc = svc.predict(X_test_sc)
    acc_svc=accuracy_score(y_test,pred_svc)
    scores_SVC.append(acc_svc)
    #KNN
    knn.fit(X_train_sc, y_train)
    pred_knn = knn.predict(X_test_sc)
    acc_knn=accuracy_score(y_test,pred_knn)
    scores_KNN.append(acc_knn)
    #CART
    cart.fit(X_train_sc, y_train)
    pred_cart = cart.predict(X_test_sc)
    acc_cart=accuracy_score(y_test,pred_cart)
    scores_CART.append(acc_cart)
    #Stacking
    sclf.fit(X_train_sc, y_train)
    pred_sc = sclf.predict(X_test_sc)
    acc_sc=accuracy_score(y_test,pred_sc)
    scores_SC.append(acc_sc)
mean_RF=np.mean(scores_Rf)
mean_SVC=np.mean(scores_SVC)
mean_KNN= np.mean(scores_KNN)
mean_CART= np.mean(scores_CART)
mean_SC= np.mean(scores_SC)
print("Score for Forest is :",mean_RF)
print("Score for SVC is :",mean_SVC)
print("Score for KNN is :",mean_KNN)
print("Score for CART is :",mean_CART)
print("Score for Stacking is :",mean_SC)


# In[12]:


import matplotlib.pyplot as plt
fig = plt.figure()
ax = fig.add_axes([0,0,2,1])
algorith = ['Forest','svc','knn','cart','Stacking']
al_score = [mean_RF,mean_SVC,mean_KNN,mean_CART,mean_SC]
ax.bar(algorith,al_score)
plt.title(' Wine Dataset ')
plt.xlabel('Algorithms')
plt.ylabel('Score')
plt.show()


# In[2]:


from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()
X= data.data
y= data.target
rkf = RepeatedKFold(n_splits=10, n_repeats=10)
rkf.get_n_splits(X, y)
print(rkf)


# In[3]:


data.target_names


# In[4]:


scores_Rf = []
mean_RF = []
scores_SVC=[]
mean_SVC=[]
scores_KNN=[]
mean_KNN=[]
scores_CART=[]
mean_CART=[]
mean_SC=[]
scores_SC=[]
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    forest = RandomForestClassifier(n_estimators=100)
    svc = SVC(C=1.0,kernel = 'linear')
    knn = KNeighborsClassifier (n_neighbors = 1)
    cart = DecisionTreeClassifier (criterion='entropy')
    lr = LogisticRegression()
    estimators = [('rf', forest),('knn', knn),('svc',svc),('DT',cart)]
    final = StackingClassifier(estimators=estimators, final_estimator=LogisticRegression())
    sclf = StackingClassifier(estimators=estimators,final_estimator=final)
    # Forest
    forest.fit(X_train_sc, y_train)
    pred_forest = forest.predict(X_test_sc)
    acc_forest=accuracy_score(y_test,pred_forest)
    scores_Rf.append(acc_forest)
    #SVC
    svc.fit(X_train_sc, y_train)
    pred_svc = svc.predict(X_test_sc)
    acc_svc=accuracy_score(y_test,pred_svc)
    scores_SVC.append(acc_svc)
    #KNN
    knn.fit(X_train_sc, y_train)
    pred_knn = knn.predict(X_test_sc)
    acc_knn=accuracy_score(y_test,pred_knn)
    scores_KNN.append(acc_knn)
    #CART
    cart.fit(X_train_sc, y_train)
    pred_cart = cart.predict(X_test_sc)
    acc_cart=accuracy_score(y_test,pred_cart)
    scores_CART.append(acc_cart)
    #Stacking
    sclf.fit(X_train_sc, y_train)
    pred_sc = sclf.predict(X_test_sc)
    acc_sc=accuracy_score(y_test,pred_sc)
    scores_SC.append(acc_sc)
mean_RF=np.mean(scores_Rf)
mean_SVC=np.mean(scores_SVC)
mean_KNN= np.mean(scores_KNN)
mean_CART= np.mean(scores_CART)
mean_SC= np.mean(scores_SC)
print("Score for Forest is :",mean_RF)
print("Score for SVC is :",mean_SVC)
print("Score for KNN is :",mean_KNN)
print("Score for CART is :",mean_CART)
print("Score for Stacking is :",mean_SC)


# In[5]:


import matplotlib.pyplot as plt
fig = plt.figure()
ax = fig.add_axes([0,0,2,1])
algorith = ['Forest','svc','knn','cart','Stacking']
al_score = [mean_RF,mean_SVC,mean_KNN,mean_CART,mean_SC]
ax.bar(algorith,al_score)
plt.title(' Wine Dataset ')
plt.xlabel('Algorithms')
plt.ylabel('Score')
plt.show()


# In[2]:


from sklearn.datasets import load_digits
digits = load_digits()

X= digits.data
y= digits.target
rkf = RepeatedKFold(n_splits=10, n_repeats=10)
rkf.get_n_splits(X, y)
print(rkf)


# In[3]:


digits.target_names


# In[7]:


scores_Rf = []
mean_RF = []
scores_SVC=[]
mean_SVC=[]
scores_KNN=[]
mean_KNN=[]
scores_CART=[]
mean_CART=[]
mean_SC=[]
scores_SC=[]
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    forest = RandomForestClassifier(n_estimators=100)
    svc = SVC(C=1.0,kernel = 'linear')
    knn = KNeighborsClassifier (n_neighbors = 1)
    cart = DecisionTreeClassifier (criterion='entropy')
    lr = LogisticRegression()
    estimators = [('rf', forest),('knn', knn),('svc',svc),('DT',cart)]
    final = StackingClassifier(estimators=estimators, final_estimator=LogisticRegression())
    sclf = StackingClassifier(estimators=estimators,final_estimator=final)
    # Forest
    forest.fit(X_train_sc, y_train)
    pred_forest = forest.predict(X_test_sc)
    acc_forest=accuracy_score(y_test,pred_forest)
    scores_Rf.append(acc_forest)
    #SVC
    svc.fit(X_train_sc, y_train)
    pred_svc = svc.predict(X_test_sc)
    acc_svc=accuracy_score(y_test,pred_svc)
    scores_SVC.append(acc_svc)
    #KNN
    knn.fit(X_train_sc, y_train)
    pred_knn = knn.predict(X_test_sc)
    acc_knn=accuracy_score(y_test,pred_knn)
    scores_KNN.append(acc_knn)
    #CART
    cart.fit(X_train_sc, y_train)
    pred_cart = cart.predict(X_test_sc)
    acc_cart=accuracy_score(y_test,pred_cart)
    scores_CART.append(acc_cart)
    #Stacking
    sclf.fit(X_train_sc, y_train)
    pred_sc = sclf.predict(X_test_sc)
    acc_sc=accuracy_score(y_test,pred_sc)
    scores_SC.append(acc_sc)
mean_RF=np.mean(scores_Rf)
mean_SVC=np.mean(scores_SVC)
mean_KNN= np.mean(scores_KNN)
mean_CART= np.mean(scores_CART)
mean_SC= np.mean(scores_SC)
print("Score for Forest is :",mean_RF)
print("Score for SVC is :",mean_SVC)
print("Score for KNN is :",mean_KNN)
print("Score for CART is :",mean_CART)
print("Score for Stacking is :",mean_SC)


# In[8]:


import matplotlib.pyplot as plt
fig = plt.figure()
ax = fig.add_axes([0,0,2,1])
algorith = ['Forest','svc','knn','cart','Stacking']
al_score = [mean_RF,mean_SVC,mean_KNN,mean_CART,mean_SC]
ax.bar(algorith,al_score)
plt.title(' Wine Dataset ')
plt.xlabel('Algorithms')
plt.ylabel('Score')
plt.show()


# In[ ]:




