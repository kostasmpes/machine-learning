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


# In[4]:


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
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    clf_DT = DecisionTreeClassifier( criterion='entropy').fit(X_train_sc, y_train)
    y_pred_bagging_SVC = clf_DT.predict(X_test_sc)
    acc_DT = accuracy_score(y_test, y_pred_bagging_SVC)
    scores_DT.append(acc_DT)
sc_m_DT = np.mean(scores_DT)
print("Score CART is :",sc_m_DT)
x = sc_m_DT


# In[6]:


import matplotlib.pyplot as plt
fig = plt.figure()
ax = fig.add_axes([0,0,1,1])
algorith = ['CART']
al_score = [x]
ax.bar(algorith,al_score)
plt.show()


# In[7]:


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
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    clf_KNN = KNeighborsClassifier(n_neighbors=1).fit(X_train_sc, y_train)
    y_pred_bagging_KNN = clf_KNN.predict(X_test_sc)
    acc_KNN = accuracy_score(y_test, y_pred_bagging_KNN)
    scores_KNN.append(acc_KNN)
sc_m_KNN = np.mean(scores_KNN)
print("Score KNN is :",sc_m_KNN)
x1 = sc_m_KNN


# In[8]:


import matplotlib.pyplot as plt
fig = plt.figure()
ax = fig.add_axes([0,0,1,1])
algorith = ['CART','KNN']
al_score = [x,x1]
ax.bar(algorith,al_score)
plt.show()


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
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    clf_SVC = SVC(C=1).fit(X_train_sc, y_train)
    y_pred_bagging_SVC = clf_SVC.predict(X_test_sc)
    acc = accuracy_score(y_test, y_pred_bagging_SVC)
    scores.append(acc)
sc_m = np.mean(scores)
print("Score SVC is :",sc_m)
x2 = sc_m


# In[11]:


import matplotlib.pyplot as plt
fig = plt.figure()
ax = fig.add_axes([0,0,1,1])
algorith = ['CART','KNN','SVC']
al_score = [x,x1,x2]
ax.bar(algorith,al_score)
plt.show()


# In[17]:


scores =[]
scores_KNN =[]
scores_DT =[]
scores_bagging=[]
score = 0
sc_m = []
sc_m_KNN = []
sc_m_DT = []
sc_m_bagging=[]
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.ensemble import BaggingClassifier
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    clf_bagging = BaggingClassifier(base_estimator=DecisionTreeClassifier(criterion='entropy'),n_estimators=100,max_features=1.0, max_samples=1.0,bootstrap_features=False,bootstrap=True).fit(X_train_sc, y_train)
    y_pred_bagging = clf_bagging.predict(X_test_sc)
    acc_bagging = accuracy_score(y_test, y_pred_bagging)
    scores_bagging.append(acc_bagging)
sc_m_bagging = np.mean(scores_bagging)
print("Score Bagging CART is :",sc_m_bagging)
x3 = sc_m_bagging


# In[18]:


import matplotlib.pyplot as plt
fig = plt.figure()
ax = fig.add_axes([0,0,1,1])
algorith = ['CART','KNN','SVC','Bagging CART']
al_score = [x,x1,x2,x3]
ax.bar(algorith,al_score)
plt.show()


# In[19]:


scores =[]
scores_KNN =[]
scores_DT =[]
scores_bagging=[]
score = 0
sc_m = []
sc_m_KNN = []
sc_m_DT = []
sc_m_bagging=[]
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.ensemble import BaggingClassifier
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    clf_bagging = BaggingClassifier(base_estimator=DecisionTreeClassifier(criterion='entropy'),n_estimators=100,max_features=0.5, max_samples=1.0,bootstrap_features=False,bootstrap=False).fit(X_train_sc, y_train)
    y_pred_bagging = clf_bagging.predict(X_test_sc)
    acc_bagging = accuracy_score(y_test, y_pred_bagging)
    scores_bagging.append(acc_bagging)
sc_m_bagging = np.mean(scores_bagging)
print("Score Random CART is :",sc_m_bagging)
x4 = sc_m_bagging


# In[20]:


import matplotlib.pyplot as plt
fig = plt.figure()
ax = fig.add_axes([0,0,1,1])
algorith = ['CART','KNN','SVC','Bagging CART','Random CART']
al_score = [x,x1,x2,x3,x4]
ax.bar(algorith,al_score)
plt.show()


# In[21]:


from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.ensemble import BaggingClassifier
sc_m_RF=[]
scores_RF=[]
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    clf_RF = RandomForestClassifier(n_estimators=100).fit(X_train_sc, y_train)
    y_pred_RF = clf_RF.predict(X_test_sc)
    acc_RF = accuracy_score(y_test, y_pred_RF)
    scores_RF.append(acc_RF)
sc_m_RF = np.mean(scores_RF)
print("Score Random Forest is :",sc_m_RF)
x5 = sc_m_RF


# In[23]:


import matplotlib.pyplot as plt
fig = plt.figure()
ax = fig.add_axes([0,0,1,1])
algorith = ['CART','KNN','SVC','Bagging CART','Random CART','RF']
al_score = [x,x1,x2,x3,x4,x5]
ax.bar(algorith,al_score)
plt.show()


# In[26]:


from sklearn.ensemble import AdaBoostClassifier
sc_m_AB=[]
scores_AB=[]
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    clf_AB = AdaBoostClassifier(n_estimators=100).fit(X_train_sc, y_train)
    y_pred_AB = clf_AB.predict(X_test_sc)
    acc_AB = accuracy_score(y_test, y_pred_AB)
    scores_AB.append(acc_AB)
sc_m_AB = np.mean(scores_AB)
print("Score AdaBoostClassifier is :",sc_m_AB)
x6 = sc_m_AB


# In[27]:


import matplotlib.pyplot as plt
fig = plt.figure()
ax = fig.add_axes([0,0,1,1])
algorith = ['CART','KNN','SVC','Bagging CART','Random CART','RF','AdaBoost']
al_score = [x,x1,x2,x3,x4,x5,x6]
ax.bar(algorith,al_score)
plt.show()


# In[29]:


from sklearn.ensemble import GradientBoostingClassifier
sc_m_GB=[]
scores_GB=[]
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    clf_GB = GradientBoostingClassifier(n_estimators=100).fit(X_train_sc, y_train)
    y_pred_GB = clf_GB.predict(X_test_sc)
    acc_GB = accuracy_score(y_test, y_pred_GB)
    scores_GB.append(acc_GB)
sc_m_GB = np.mean(scores_GB)
print("Score GradientBoostingClassifier is :",sc_m_GB)
x7 = sc_m_GB


# In[36]:


import matplotlib.pyplot as plt
fig = plt.figure()
ax = fig.add_axes([0,0,2,1])
algorith = ['CART','KNN','SVC','Bagging CART','Random CART','RF','AdaBoost','Gradient']
al_score = [x,x1,x2,x3,x4,x5,x6,x7]
ax.bar(algorith,al_score)
plt.title('Algorithms VS Score')
plt.xlabel('Algorithms')
plt.ylabel('Score')
plt.show()


# In[37]:


from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()
X= data.data
y= data.target
rkf = RepeatedKFold(n_splits=10, n_repeats=10)
rkf.get_n_splits(X, y)
print(rkf)


# In[38]:


data.target_names


# In[39]:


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
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    clf_DT = DecisionTreeClassifier( criterion='entropy').fit(X_train_sc, y_train)
    y_pred_bagging_SVC = clf_DT.predict(X_test_sc)
    acc_DT = accuracy_score(y_test, y_pred_bagging_SVC)
    scores_DT.append(acc_DT)
sc_m_DT = np.mean(scores_DT)
print("Score CART is :",sc_m_DT)
x = sc_m_DT


# In[40]:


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
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    clf_KNN = KNeighborsClassifier(n_neighbors=1).fit(X_train_sc, y_train)
    y_pred_bagging_KNN = clf_KNN.predict(X_test_sc)
    acc_KNN = accuracy_score(y_test, y_pred_bagging_KNN)
    scores_KNN.append(acc_KNN)
sc_m_KNN = np.mean(scores_KNN)
print("Score KNN is :",sc_m_KNN)
x1 = sc_m_KNN


# In[41]:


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
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    clf_SVC = SVC(C=1).fit(X_train_sc, y_train)
    y_pred_bagging_SVC = clf_SVC.predict(X_test_sc)
    acc = accuracy_score(y_test, y_pred_bagging_SVC)
    scores.append(acc)
sc_m = np.mean(scores)
print("Score SVC is :",sc_m)
x2 = sc_m


# In[42]:


scores =[]
scores_KNN =[]
scores_DT =[]
scores_bagging=[]
score = 0
sc_m = []
sc_m_KNN = []
sc_m_DT = []
sc_m_bagging=[]
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.ensemble import BaggingClassifier
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    clf_bagging = BaggingClassifier(base_estimator=DecisionTreeClassifier(criterion='entropy'),n_estimators=100,max_features=1.0, max_samples=1.0,bootstrap_features=False,bootstrap=True).fit(X_train_sc, y_train)
    y_pred_bagging = clf_bagging.predict(X_test_sc)
    acc_bagging = accuracy_score(y_test, y_pred_bagging)
    scores_bagging.append(acc_bagging)
sc_m_bagging = np.mean(scores_bagging)
print("Score Bagging CART is :",sc_m_bagging)
x3 = sc_m_bagging


# In[43]:


scores =[]
scores_KNN =[]
scores_DT =[]
scores_bagging=[]
score = 0
sc_m = []
sc_m_KNN = []
sc_m_DT = []
sc_m_bagging=[]
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.ensemble import BaggingClassifier
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    clf_bagging = BaggingClassifier(base_estimator=DecisionTreeClassifier(criterion='entropy'),n_estimators=100,max_features=0.5, max_samples=1.0,bootstrap_features=False,bootstrap=False).fit(X_train_sc, y_train)
    y_pred_bagging = clf_bagging.predict(X_test_sc)
    acc_bagging = accuracy_score(y_test, y_pred_bagging)
    scores_bagging.append(acc_bagging)
sc_m_bagging = np.mean(scores_bagging)
print("Score Random CART is :",sc_m_bagging)
x4 = sc_m_bagging


# In[44]:


from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.ensemble import BaggingClassifier
sc_m_RF=[]
scores_RF=[]
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    clf_RF = RandomForestClassifier(n_estimators=100).fit(X_train_sc, y_train)
    y_pred_RF = clf_RF.predict(X_test_sc)
    acc_RF = accuracy_score(y_test, y_pred_RF)
    scores_RF.append(acc_RF)
sc_m_RF = np.mean(scores_RF)
print("Score Random Forest is :",sc_m_RF)
x5 = sc_m_RF


# In[45]:


from sklearn.ensemble import AdaBoostClassifier
sc_m_AB=[]
scores_AB=[]
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    clf_AB = AdaBoostClassifier(n_estimators=100).fit(X_train_sc, y_train)
    y_pred_AB = clf_AB.predict(X_test_sc)
    acc_AB = accuracy_score(y_test, y_pred_AB)
    scores_AB.append(acc_AB)
sc_m_AB = np.mean(scores_AB)
print("Score AdaBoostClassifier is :",sc_m_AB)
x6 = sc_m_AB


# In[46]:


from sklearn.ensemble import GradientBoostingClassifier
sc_m_GB=[]
scores_GB=[]
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    clf_GB = GradientBoostingClassifier(n_estimators=100).fit(X_train_sc, y_train)
    y_pred_GB = clf_GB.predict(X_test_sc)
    acc_GB = accuracy_score(y_test, y_pred_GB)
    scores_GB.append(acc_GB)
sc_m_GB = np.mean(scores_GB)
print("Score GradientBoostingClassifier is :",sc_m_GB)
x7 = sc_m_GB


# In[47]:


import matplotlib.pyplot as plt
fig = plt.figure()
ax = fig.add_axes([0,0,2,1])
algorith = ['CART','KNN','SVC','Bagging CART','Random CART','RF','AdaBoost','Gradient']
al_score = [x,x1,x2,x3,x4,x5,x6,x7]
ax.bar(algorith,al_score)
plt.title(' breast_cancer ')
plt.xlabel('Algorithms')
plt.ylabel('Score')
plt.show()


# In[48]:


from sklearn.datasets import load_digits
digits = load_digits()

X= digits.data
y= digits.target
rkf = RepeatedKFold(n_splits=10, n_repeats=10)
rkf.get_n_splits(X, y)
print(rkf)


# In[49]:


digits.target_names


# In[50]:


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
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    clf_DT = DecisionTreeClassifier( criterion='entropy').fit(X_train_sc, y_train)
    y_pred_bagging_SVC = clf_DT.predict(X_test_sc)
    acc_DT = accuracy_score(y_test, y_pred_bagging_SVC)
    scores_DT.append(acc_DT)
sc_m_DT = np.mean(scores_DT)
print("Score CART is :",sc_m_DT)
x = sc_m_DT


# In[51]:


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
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    clf_KNN = KNeighborsClassifier(n_neighbors=1).fit(X_train_sc, y_train)
    y_pred_bagging_KNN = clf_KNN.predict(X_test_sc)
    acc_KNN = accuracy_score(y_test, y_pred_bagging_KNN)
    scores_KNN.append(acc_KNN)
sc_m_KNN = np.mean(scores_KNN)
print("Score KNN is :",sc_m_KNN)
x1 = sc_m_KNN


# In[52]:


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
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    clf_SVC = SVC(C=1).fit(X_train_sc, y_train)
    y_pred_bagging_SVC = clf_SVC.predict(X_test_sc)
    acc = accuracy_score(y_test, y_pred_bagging_SVC)
    scores.append(acc)
sc_m = np.mean(scores)
print("Score SVC is :",sc_m)
x2 = sc_m


# In[53]:


scores =[]
scores_KNN =[]
scores_DT =[]
scores_bagging=[]
score = 0
sc_m = []
sc_m_KNN = []
sc_m_DT = []
sc_m_bagging=[]
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.ensemble import BaggingClassifier
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    clf_bagging = BaggingClassifier(base_estimator=DecisionTreeClassifier(criterion='entropy'),n_estimators=100,max_features=1.0, max_samples=1.0,bootstrap_features=False,bootstrap=True).fit(X_train_sc, y_train)
    y_pred_bagging = clf_bagging.predict(X_test_sc)
    acc_bagging = accuracy_score(y_test, y_pred_bagging)
    scores_bagging.append(acc_bagging)
sc_m_bagging = np.mean(scores_bagging)
print("Score Bagging CART is :",sc_m_bagging)
x3 = sc_m_bagging


# In[54]:


scores =[]
scores_KNN =[]
scores_DT =[]
scores_bagging=[]
score = 0
sc_m = []
sc_m_KNN = []
sc_m_DT = []
sc_m_bagging=[]
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.ensemble import BaggingClassifier
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    clf_bagging = BaggingClassifier(base_estimator=DecisionTreeClassifier(criterion='entropy'),n_estimators=100,max_features=0.5, max_samples=1.0,bootstrap_features=False,bootstrap=False).fit(X_train_sc, y_train)
    y_pred_bagging = clf_bagging.predict(X_test_sc)
    acc_bagging = accuracy_score(y_test, y_pred_bagging)
    scores_bagging.append(acc_bagging)
sc_m_bagging = np.mean(scores_bagging)
print("Score Random CART is :",sc_m_bagging)
x4 = sc_m_bagging


# In[55]:


from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.ensemble import BaggingClassifier
sc_m_RF=[]
scores_RF=[]
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    clf_RF = RandomForestClassifier(n_estimators=100).fit(X_train_sc, y_train)
    y_pred_RF = clf_RF.predict(X_test_sc)
    acc_RF = accuracy_score(y_test, y_pred_RF)
    scores_RF.append(acc_RF)
sc_m_RF = np.mean(scores_RF)
print("Score Random Forest is :",sc_m_RF)
x5 = sc_m_RF


# In[56]:


from sklearn.ensemble import AdaBoostClassifier
sc_m_AB=[]
scores_AB=[]
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    clf_AB = AdaBoostClassifier(n_estimators=100).fit(X_train_sc, y_train)
    y_pred_AB = clf_AB.predict(X_test_sc)
    acc_AB = accuracy_score(y_test, y_pred_AB)
    scores_AB.append(acc_AB)
sc_m_AB = np.mean(scores_AB)
print("Score AdaBoostClassifier is :",sc_m_AB)
x6 = sc_m_AB


# In[57]:


from sklearn.ensemble import GradientBoostingClassifier
sc_m_GB=[]
scores_GB=[]
for i, (train_index, test_index) in enumerate(rkf.split(X,y)):
    X_train = X[train_index]
    y_train = y[train_index]
    X_test = X[test_index]
    y_test = y[test_index]
    sc = StandardScaler().fit(X_train)
    X_train_sc = sc.transform(X_train)
    X_test_sc = sc.transform(X_test)
    clf_GB = GradientBoostingClassifier(n_estimators=100).fit(X_train_sc, y_train)
    y_pred_GB = clf_GB.predict(X_test_sc)
    acc_GB = accuracy_score(y_test, y_pred_GB)
    scores_GB.append(acc_GB)
sc_m_GB = np.mean(scores_GB)
print("Score GradientBoostingClassifier is :",sc_m_GB)
x7 = sc_m_GB


# In[58]:


import matplotlib.pyplot as plt
fig = plt.figure()
ax = fig.add_axes([0,0,2,1])
algorith = ['CART','KNN','SVC','Bagging CART','Random CART','RF','AdaBoost','Gradient']
al_score = [x,x1,x2,x3,x4,x5,x6,x7]
ax.bar(algorith,al_score)
plt.title(' Digit DataSet ')
plt.xlabel('Algorithms')
plt.ylabel('Score')
plt.show()


# In[ ]:




