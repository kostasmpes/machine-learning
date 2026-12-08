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
from sklearn.datasets import make_classification


# In[2]:


data = load_wine()


# In[3]:


X= data.data
y= data.target
rkf = RepeatedKFold(n_splits=10, n_repeats=10)
rkf.get_n_splits(X, y)
print(rkf)


# In[4]:


X, y = make_classification(
    n_samples=500,  # row number
    n_features=20, # feature numbers
    n_informative=15, # The number of informative features
    n_redundant = 5, # The number of redundant features
    n_classes = 2, # The number of classes 
    n_clusters_per_class=5,#The number of clusters per class
    class_sep=0.1
)


# In[5]:


from statistics import mean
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
list_sep=[]
list_RF=[]
list_SVC=[]
list_KNN=[]
list_CART=[]
list_SC=[]
class__sep = [0.1,0.3,0.5,0.7,0.9]
for j in  class__sep:
    for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
        X, y = make_classification(
        n_samples=500,  # row number
        n_features=20, # feature numbers
        n_informative=15, # The number of informative features
        n_redundant = 5, # The number of redundant features
        n_classes = 2, # The number of classes 
        n_clusters_per_class=5,#The number of clusters per class
        class_sep=j)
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
    print("For class_sep",j,"Score for Forest is :",mean_RF)
    list_RF.append(mean_RF)
    print("For class_sep",j,"Score for SVC is :",mean_SVC)
    list_SVC.append(mean_SVC)
    print("For class_sep",j,"Score for KNN is :",mean_KNN)
    list_KNN.append(mean_KNN)
    print("For class_sep",j,"Score for CART is :",mean_CART)
    list_CART.append(mean_CART)
    print("For class_sep",j,"Score for Stacking is :",mean_SC)
    list_SC.append(mean_SC)
    #list_sep = np.mean(mean_CART,mean_KNN,mean_RF,mean_SC,mean_SVC)
    #print("For class_sep",j,"Mean is ",list_sep)
#print("Mean_RF",mean(list_RF))
print("RF",list_RF)
print("SVC",list_SVC)
print("KNN",list_KNN)
print("CART",list_CART)
print("Stacking",list_SC)


# In[6]:


import matplotlib.pyplot as plt
plt.figure(figsize=(9,6))
plt.plot(class__sep,list_RF ,color='red',markersize=10,label='RF')
plt.plot(class__sep,list_SVC ,color='green',markersize=10,label='SVC')
plt.plot(class__sep,list_KNN ,color='blue',markersize=10,label='KNN')
plt.plot(class__sep,list_CART ,color='yellow',markersize=10,label='CART')
plt.plot(class__sep,list_SC ,color='orange',markersize=10,label='Stacking')
plt.xlabel("n_estimators", fontsize = 18)
plt.ylabel("score", fontsize = 18)
plt.title("Score in Make Classification for Wine Dataset")
plt.legend(['Class Sep RF','Class Sep SVC','Class Sep KNN','Class Sep CART','Class Sep Stacking'])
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


X, y = make_classification(
    n_samples=500,  # row number
    n_features=20, # feature numbers
    n_informative=15, # The number of informative features
    n_redundant = 5, # The number of redundant features
    n_classes = 2, # The number of classes 
    n_clusters_per_class=5,#The number of clusters per class
    class_sep=0.1
)


# In[9]:


from statistics import mean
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
list_sep=[]
list_RF=[]
list_SVC=[]
list_KNN=[]
list_CART=[]
list_SC=[]
class__sep = [0.1,0.3,0.5,0.7,0.9]
for j in  class__sep:
    for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
        X, y = make_classification(
        n_samples=500,  # row number
        n_features=20, # feature numbers
        n_informative=15, # The number of informative features
        n_redundant = 5, # The number of redundant features
        n_classes = 2, # The number of classes 
        n_clusters_per_class=5,#The number of clusters per class
        class_sep=j)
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
    print("For class_sep",j,"Score for Forest is :",mean_RF)
    list_RF.append(mean_RF)
    print("For class_sep",j,"Score for SVC is :",mean_SVC)
    list_SVC.append(mean_SVC)
    print("For class_sep",j,"Score for KNN is :",mean_KNN)
    list_KNN.append(mean_KNN)
    print("For class_sep",j,"Score for CART is :",mean_CART)
    list_CART.append(mean_CART)
    print("For class_sep",j,"Score for Stacking is :",mean_SC)
    list_SC.append(mean_SC)
    #list_sep = np.mean(mean_CART,mean_KNN,mean_RF,mean_SC,mean_SVC)
    #print("For class_sep",j,"Mean is ",list_sep)
#print("Mean_RF",mean(list_RF))
print("RF",list_RF)
print("SVC",list_SVC)
print("KNN",list_KNN)
print("CART",list_CART)
print("Stacking",list_SC)


# In[10]:


import matplotlib.pyplot as plt
plt.figure(figsize=(9,6))
plt.plot(class__sep,list_RF ,color='red',markersize=10,label='RF')
plt.plot(class__sep,list_SVC ,color='green',markersize=10,label='SVC')
plt.plot(class__sep,list_KNN ,color='blue',markersize=10,label='KNN')
plt.plot(class__sep,list_CART ,color='yellow',markersize=10,label='CART')
plt.plot(class__sep,list_SC ,color='orange',markersize=10,label='Stacking')
plt.xlabel("n_estimators", fontsize = 18)
plt.ylabel("score", fontsize = 18)
plt.title("Score in Make Classification for  breast_cancer  Dataset")
plt.legend(['Class Sep RF','Class Sep SVC','Class Sep KNN','Class Sep CART','Class Sep Stacking'])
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


# In[4]:


X, y = make_classification(
    n_samples=500,  # row number
    n_features=20, # feature numbers
    n_informative=15, # The number of informative features
    n_redundant = 5, # The number of redundant features
    n_classes = 2, # The number of classes 
    n_clusters_per_class=5,#The number of clusters per class
    class_sep=0.1
)


# In[5]:


from statistics import mean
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
list_sep=[]
list_RF=[]
list_SVC=[]
list_KNN=[]
list_CART=[]
list_SC=[]
class__sep = [0.1,0.3,0.5,0.7,0.9]
for j in  class__sep:
    for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
        X, y = make_classification(
        n_samples=500,  # row number
        n_features=20, # feature numbers
        n_informative=15, # The number of informative features
        n_redundant = 5, # The number of redundant features
        n_classes = 2, # The number of classes 
        n_clusters_per_class=5,#The number of clusters per class
        class_sep=j)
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
    print("For class_sep",j,"Score for Forest is :",mean_RF)
    list_RF.append(mean_RF)
    print("For class_sep",j,"Score for SVC is :",mean_SVC)
    list_SVC.append(mean_SVC)
    print("For class_sep",j,"Score for KNN is :",mean_KNN)
    list_KNN.append(mean_KNN)
    print("For class_sep",j,"Score for CART is :",mean_CART)
    list_CART.append(mean_CART)
    print("For class_sep",j,"Score for Stacking is :",mean_SC)
    list_SC.append(mean_SC)
    #list_sep = np.mean(mean_CART,mean_KNN,mean_RF,mean_SC,mean_SVC)
    #print("For class_sep",j,"Mean is ",list_sep)
#print("Mean_RF",mean(list_RF))
print("RF",list_RF)
print("SVC",list_SVC)
print("KNN",list_KNN)
print("CART",list_CART)
print("Stacking",list_SC)


# In[6]:


import matplotlib.pyplot as plt
plt.figure(figsize=(9,6))
plt.plot(class__sep,list_RF ,color='red',markersize=10,label='RF')
plt.plot(class__sep,list_SVC ,color='green',markersize=10,label='SVC')
plt.plot(class__sep,list_KNN ,color='blue',markersize=10,label='KNN')
plt.plot(class__sep,list_CART ,color='yellow',markersize=10,label='CART')
plt.plot(class__sep,list_SC ,color='orange',markersize=10,label='Stacking')
plt.xlabel("n_estimators", fontsize = 18)
plt.ylabel("score", fontsize = 18)
plt.title("Score in Make Classification for Digit Dataset")
plt.legend(['Class Sep RF','Class Sep SVC','Class Sep KNN','Class Sep CART','Class Sep Stacking'])
plt.show()


# In[ ]:




