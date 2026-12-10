# %% [In 48]
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# %matplotlib inline

# %% [In 49]
df = pd.read_csv('Raisin_Dataset1.csv')

# %% [In 50]
df.head()

# %% [In 30]
df.info()

# %% [In 31]
from sklearn.model_selection import train_test_split

# %% [In 32]
X = df.drop('Class',axis=1)
y = df['Class']

# %% [In 33]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30)

# %% [In 34]
from sklearn.tree import DecisionTreeClassifier

# %% [In 35]
dtree = DecisionTreeClassifier(criterion='gini',ccp_alpha=0.0)

# %% [In 36]
dtree.get_params()

# %% [In 37]
dtree.fit(X_train,y_train)

# %% [In 38]
predictions = dtree.predict(X_test)

# %% [In 39]
from sklearn.metrics import classification_report,confusion_matrix

# %% [In 40]
print(classification_report(y_test,predictions))

# %% [In 41]
print(confusion_matrix(y_test,predictions))

# %% [In 42]
from sklearn.metrics import accuracy_score
print(accuracy_score(y_test,predictions))

# %% [In 43]
dtree.get_n_leaves()

# %% [In 44]
#dtree.get_params()

# %% [In 45]
from IPython.display import Image  
#from sklearn.externals.six import StringIO  
from six import StringIO
from sklearn.tree import export_graphviz
import pydot 

features = list(df.columns[:7])
features

# %% [In 47]
dot_data = StringIO()  
export_graphviz(dtree, out_file=dot_data,feature_names=features,filled=True,rounded=True)

graph = pydot.graph_from_dot_data(dot_data.getvalue())  
Image(graph[0].create_png())  

# %%
 
