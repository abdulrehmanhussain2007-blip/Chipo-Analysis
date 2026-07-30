import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib
matplotlib.use('TkAgg')
titan=pd.read_csv("titanic_train.csv")
print(titan.head())
print(titan.info())
print(titan.isnull())
print(titan.isnull().sum)
sns.heatmap(titan.isnull())
plt.show()
Box Plot on the bases of clases
sns.boxplot(x="Pclass",y="Age",data=titan)
plt.show()
#Imputation:Method used for substituting missing data with a different value
#Imputation function
def impute_age(cols):
    age=cols[0]
    Pclass=cols[1]
    if pd.isnull(age):
        if Pclass==1:
            return 37
        elif Pclass==2:
            return 28
        else:
            return 24
    else:
        return age
titan['Age']=titan[['Age','Pclass']].apply(impute_age,axis=1)
sns.heatmap(titan.isnull())
plt.show()
#Remove dummies, Encoded catagorical variable
gender=pd.get_dummies(titan['Gender'],drop_first=True,dtype=int)
embark=pd.get_dummies(titan['Embarked'],drop_first=True,dtype=int)
titan.drop(['PassengerId','Cabin','Embarked','Ticket','Name','Gender'],inplace=True,axis=1)
#Merge encoded features
titan=pd.concat([titan,gender,embark],axis=1)
print(titan.head())
x=titan.drop('Survived',axis=1)
y=titan['Survived']
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split( x, y, test_size=0.33, random_state=101)
print(X_train)
print(X_test)
from sklearn.linear_model import LogisticRegression
lr=LogisticRegression()
lr.fit(X_train,y_train)
predictions=lr.predict(X_test)
print(predictions)
#MisClassification
#(FP+FN)/Total=0.2
#Accuracy
#(TP+TN)/Total=0.8
from sklearn.metrics import classification_report,confusion_matrix
print(confusion_matrix(y_test,predictions))
print(classification_report(y_test,predictions))
#count plot of survived vs pclass , sibsp , age and add hue of 
sns.countplot(x='Pclass',data=titan,hue='Survived')
plt.show()
sns.countplot(x='SibSp',data=titan,hue='Survived')
plt.show()
sns.histplot(x='Age',data=titan,hue='Survived',multiple='stack')
plt.show()