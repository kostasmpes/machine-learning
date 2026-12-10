# %% [In 12]
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# %matplotlib inline

# %% [In 13]
df = pd.read_csv('Raisin_Dataset1.csv')

# %% [In 14]
df.head()

# %% [In 15]
df.info()

# %% [In 16]
from sklearn.model_selection import train_test_split

# %% [In 17]
X = df.drop('Class',axis=1)
y = df['Class']

# %% [In 18]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30)

# %% [In 19]
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
# %matplotlib inline

# %% [In 20]
list_train = []
for a in np.arange(0,1.1,0.1):
    
    dtree = DecisionTreeClassifier(criterion='gini',ccp_alpha=a,random_state = 0)
    dtree.fit(X_train, y_train)           
    pred_train=dtree.predict(X_train)  
    acc=accuracy_score(y_train,pred_train)
    list_train.append(acc) 
    print('Accuracy train value for : ' , a , 'is:', acc)
    a = a+0.1

# %% [In 21]
list_test = []
for a in np.arange(0,1.1,0.1):
    
    dtree = DecisionTreeClassifier(criterion='gini',ccp_alpha=a,random_state = 0)
    dtree.fit(X_train, y_train)           
    pred_test=dtree.predict(X_test)  
    acc1=accuracy_score(y_test,pred_test)
    list_test.append(acc1) 
    print('Accuracy  test value for : ' , a , 'is:', acc1)
    a = a+0.1

# %% [In 22]
plt.figure(figsize=(10,6))
plt.plot(np.arange(0,1.1,0.1),list_train,color='green',markersize=10,label='Training')
plt.plot(np.arange(0,1.1,0.1),list_test,color='red',markersize=10,label='Test')
plt.legend()
plt.title('ccp_alpha VS accuracy')
plt.xlabel('a values')
plt.ylabel('accuracy')

# %%
 

# %%
 
