import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import streamlit as st


df=pd.read_csv(r"C:\Users\ABHIJITH\Desktop\diabetes.csv")



x=df.iloc[ : ,0:8]

y=df.iloc[ : ,-1]



from sklearn.preprocessing import MinMaxScaler
mm=MinMaxScaler()
mm.fit(x)
x=mm.transform(x)


from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)



x_train.shape
y_train.shape


from sklearn.neighbors import KNeighborsClassifier
knn=KNeighborsClassifier(n_neighbors=5)
knn.fit(x_train,y_train)

y_predict=knn.predict(x_test)

from sklearn.metrics import accuracy_score
print(accuracy_score(y_test,y_predict))
