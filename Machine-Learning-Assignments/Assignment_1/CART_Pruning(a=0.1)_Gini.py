# %% [In 18]
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# %matplotlib inline

# %% [In 19]
df = pd.read_csv('Raisin_Dataset1.csv')

# %% [In 20]
df.head()

# %% [In 21]
df.info()

# %% [In 22]
from sklearn.model_selection import train_test_split

# %% [In 23]
X = df.drop('Class',axis=1)
y = df['Class']

# %% [In 24]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30)

# %% [In 25]
from sklearn.tree import DecisionTreeClassifier

# %% [In 28]
dtree = DecisionTreeClassifier(criterion='gini',ccp_alpha=0.1,random_state = 0)

# %% [In 29]
dtree.get_params()

# %% [In 30]
dtree.fit(X_train,y_train)

# %% [In 31]
predictions = dtree.predict(X_test)

# %% [In 32]
from sklearn.metrics import classification_report,confusion_matrix

# %% [In 33]
print(classification_report(y_test,predictions))

# %% [In 34]
print(confusion_matrix(y_test,predictions))

# %% [In 35]
from sklearn.metrics import accuracy_score
print(accuracy_score(y_test,predictions))

# %% [In 36]
dtree.get_n_leaves()

# %% [In 37]
from IPython.display import Image  
#from sklearn.externals.six import StringIO  
from six import StringIO
from sklearn.tree import export_graphviz
import pydot 

features = list(df.columns[:7])
features

# %% [In 38]
dot_data = StringIO()  
export_graphviz(dtree, out_file=dot_data,feature_names=features,filled=True,rounded=True)

graph = pydot.graph_from_dot_data(dot_data.getvalue())  
Image(graph[0].create_png()) 

# %%
 
