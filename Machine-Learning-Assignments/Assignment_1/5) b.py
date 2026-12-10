# %% [In 1]
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# %matplotlib inline

# %% [In 2]
df = pd.read_csv('Raisin_Dataset1.csv')

# %% [In 3]
df.head()

# %% [In 4]
df.info()

# %% [In 5]
from sklearn.model_selection import train_test_split

# %% [In 6]
X = df.drop('Class',axis=1)
y = df['Class']

# %% [In 7]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30)

# %% [In 8]
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
# %matplotlib inline
from sklearn.model_selection import cross_validate

# %% [In 9]
list_train = []
for a in np.arange(0,1.1,0.1):
    
    dtree = DecisionTreeClassifier(criterion='gini',ccp_alpha=a,random_state = 0)
    model=dtree.fit(X_train, y_train)           
    cv_results = cross_validate(model, X_train, y_train, cv=10)
    acc=cv_results['test_score']
    rest=acc.mean()
    list_train.append(rest) 
    print('Accuracy train value for cross-validation : ' , a , 'is:', rest)

# %% [In 10]
plt.figure(figsize=(10,6))
plt.plot(np.arange(0,1.1,0.1),list_train,color='green',markersize=10,label='Training cross-val')
#plt.plot(np.arange(0,1.1,0.1),list_test,color='red',markersize=10,label='Test')
plt.legend()
plt.title('ccp_alpha VS accuracy for cross-validation')
plt.xlabel('a values')
plt.ylabel('accuracy')

# %%
 
