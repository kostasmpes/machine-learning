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
from sklearn.tree import DecisionTreeClassifier
dtree = DecisionTreeClassifier(criterion='gini',ccp_alpha=0.0,random_state = 0)

# %% [In 8]
dtree.get_params()

# %% [In 9]
model=dtree.fit(X,y)

# %% [In 10]
from sklearn.model_selection import cross_validate
cv_results = cross_validate(model, X, y, cv=10)

# %% [In 11]
scores=cv_results['test_score']

# %% [In 12]
scores.mean()
print('Accuracy is :',scores.mean())

# %% [In 13]
model.get_n_leaves()

# %% [In 14]
from IPython.display import Image  
#from sklearn.externals.six import StringIO  
from six import StringIO
from sklearn.tree import export_graphviz
import pydot 

features = list(df.columns[:7])
features

# %% [In 15]
dot_data = StringIO()  
export_graphviz(dtree, out_file=dot_data,feature_names=features,filled=True,rounded=True)

graph = pydot.graph_from_dot_data(dot_data.getvalue())  
Image(graph[0].create_png()) 

# %%
 

# %%
 
