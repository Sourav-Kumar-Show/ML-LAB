from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

# a) Load and split (80/20)
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# b) Standardize
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# c) KNN with k = 5
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# d) Gaussian Naive Bayes
nb = GaussianNB()
nb.fit(X_train, y_train)

# e) Compare accuracy
knn_acc = accuracy_score(y_test, knn.predict(X_test))
nb_acc = accuracy_score(y_test, nb.predict(X_test))
print("KNN accuracy:", knn_acc)
print("Naive Bayes accuracy:", nb_acc)

if knn_acc > nb_acc:
    print("KNN performs better")
elif nb_acc > knn_acc:
    print("Naive Bayes performs better")
else:
    print("Both perform equally well")
