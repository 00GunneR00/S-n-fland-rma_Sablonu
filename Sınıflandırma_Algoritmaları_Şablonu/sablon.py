import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

data = pd.read_excel('Iris.xls')
print(data.head())

x = data.iloc[:,:4].values
print(x)
y = data.iloc[:,4:].values
print(y)
    
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.33, random_state=5)

standart_scaler = StandardScaler()
X_train = standart_scaler.fit_transform(x_train)
X_test = standart_scaler.transform(x_test)

print(X_train)

from sklearn.linear_model import LogisticRegression
logReg=LogisticRegression(random_state=5)
logReg.fit(X_train,y_train)
y_tahmin=logReg.predict(X_test)
print("Tahmin edilen değerler \n",y_tahmin)

degerlendirme=confusion_matrix(y_test,y_tahmin)
print("Değerlendirme \n",degerlendirme)

from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=5, metric="minkowski")
knn.fit(X_train,y_train)
y_tahmin = knn.predict(X_test)
print("Tahmin edilen değerler \n",y_tahmin)

knn_degerlendirme=confusion_matrix(y_test,y_tahmin)
print("\n Değerlendirme \n",knn_degerlendirme)

from sklearn.svm import SVC
svc = SVC(kernel="rbf")
svc.fit(X_train,y_train)
y_tahmin = svc.predict(X_test)
print("Tahmin edilen değerler \n",y_tahmin)

svc_degerlendirme=confusion_matrix(y_test,y_tahmin)
print("\n Değerlendirme \n",svc_degerlendirme)

from sklearn.naive_bayes import GaussianNB
gaus_nb = GaussianNB()
gaus_nb.fit(X_train,y_train)
y_tahmin = gaus_nb.predict(X_test)
print("Tahmin edilen değerler \n",y_tahmin)

gaus_nb_degerlendirme=confusion_matrix(y_test,y_tahmin)
print("\n Değerlendirme \n",gaus_nb_degerlendirme)

from sklearn.tree import DecisionTreeClassifier
dtc = DecisionTreeClassifier(criterion="entropy")
dtc.fit(X_train,y_train)
y_tahmin = dtc.predict(X_test)
print("Tahmin edilen değerler \n",y_tahmin)

dtc_degerlendirme=confusion_matrix(y_test,y_tahmin)
print("\n Değerlendirme \n",dtc_degerlendirme)

from sklearn.ensemble import RandomForestClassifier
rfc = RandomForestClassifier(n_estimators=10, criterion="entropy")
rfc.fit(X_train,y_train)
y_tahmin = rfc.predict(X_test)
print("Tahmin edilen değerler \n",y_tahmin)

rfc_degerlendirme=confusion_matrix(y_test,y_tahmin)
print("\n Değerlendirme \n",rfc_degerlendirme)

# ROC , TPR, FPR değerleri 
y_proba = rfc.predict_proba(X_test)
print(y_test)
print(y_proba[:,0])

from sklearn import metrics
fpr , tpr , thold = metrics.roc_curve(y_test,y_proba[:,0],pos_label='e')
print(fpr)
print(tpr)

from sklearn.ensemble import GradientBoostingClassifier
gbc = GradientBoostingClassifier(n_estimators=10)
gbc.fit(X_train,y_train)
y_tahmin = gbc.predict(X_test)
print("Tahmin edilen değerler \n",y_tahmin)

gbc_degerlendirme=confusion_matrix(y_test,y_tahmin)
print("\n Değerlendirme \n",gbc_degerlendirme)

y_proba_gbc = gbc.predict_proba(X_test)
fpr_gbc , tpr_gbc , thold_gbc = metrics.roc_curve(y_test,y_proba_gbc[:,0],pos_label='e')
print(fpr_gbc)
print(tpr_gbc)
