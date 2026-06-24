import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import streamlit as st




df=pd.read_csv("diabetes.csv")



x=df.iloc[ : ,0:8]

y=df.iloc[ : ,-1]



from sklearn.preprocessing import MinMaxScaler
mm=MinMaxScaler()
mm.fit(x)
x=mm.transform(x)


from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)






from sklearn.neighbors import KNeighborsClassifier
knn=KNeighborsClassifier(n_neighbors=5)
knn.fit(x_train,y_train)

y_predict=knn.predict(x_test)

from sklearn.metrics import accuracy_score
print(accuracy_score(y_test,y_predict))

#STREAMLIT

st.title("Diabetes Prediction App")
st.write("Enter Patient details in the sidebar to predict diabetes.")





st.set_page_config(
    page_title="Diabetes Predictor",
    page_icon="🩺")


# sidebar inputs 
st.sidebar.header("Input Features")

# print(df['Glucose'].min())
# print(df['Glucose'].max())
# print(df['Pregnancies'].min())
# print(df['Pregnancies'].max())

# number_input => that create box on screen where the user can type or click arrows to enter a no:
pregnancies=st.sidebar.number_input('pregnancies',min_value=0,max_value=20,value=2)
glucose=st.sidebar.number_input('glucose',min_value=0,max_value=200,value=90)
blood_pressure=st.sidebar.number_input('blood_pressure',min_value=0,max_value=150,value=85)
skin_thickness=st.sidebar.number_input('skin_thickness',min_value=0,max_value=100,value=25)
insulin=st.sidebar.number_input('insulin',min_value=0,max_value=900,value=100)
bmi=st.sidebar.number_input('BMI',min_value=0.0,max_value=70.0,value=25.0)
diabetes_pedigree=st.sidebar.number_input('diabetes_pedigree',min_value=0.0,max_value=3.0,value=0.3)
age=st.sidebar.number_input('Age',min_value=1,max_value=110,value=32)


# converting into data frame 

input_df = pd.DataFrame([[pregnancies, glucose, blood_pressure, skin_thickness,
                           insulin, bmi, diabetes_pedigree, age]],
                         columns=['Pregnancies', 'Glucose', 'BloodPressure', 
                                  'SkinThickness', 'Insulin', 'BMI', 
                                  'DiabetesPedigreeFunction', 'Age'])

# prediction button 
if st.sidebar.button('Predict'):
  
    # make prediction 
    input_scaled = mm.transform(input_df)
    prediction=knn.predict(input_scaled)[0]
    non_diabetic_probability=knn.predict_proba(input_scaled)[0][0]*100
    diabetic_probability=knn.predict_proba(input_scaled)[0][1]*100

    if prediction==1:
        st.error("Patient is DIABETIC")
    else:
        st.success("Patient is NOT DIABETIC")

    st.subheader("Risk Analysis")
    prob=diabetic_probability/100

    if prob<0.3:
        st.success("Low Risk")
    elif prob<0.7:
        st.warning("Medium Risk")
    else:
        st.error("High Risk")
        
    # st.write(f"Not Diabetic Probability: {non_diabetic_probability:.2f}%")
    # st.write(f"Diabetic Probability: {diabetic_probability:.2f}%")

