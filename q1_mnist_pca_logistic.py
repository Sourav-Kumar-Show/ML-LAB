from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# a) Load MNIST and flatten the images
mnist = fetch_openml("mnist_784", version=1, as_frame=False)
images = mnist.data.reshape(-1, 28, 28)        # 70000 images of 28x28
X = images.reshape(len(images), -1) / 255.0    # flatten to 784 features, scale to 0-1
y = mnist.target
print("Feature shape:", X.shape)

# Split: 60000 for training, 10000 for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=10000, random_state=42)

# b) Reduce to 50 principal components
pca = PCA(n_components=50, random_state=42)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)
print("Reduced shape:", X_train_pca.shape)

# c) Train Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train_pca, y_train)

# d) Test and print accuracy
y_pred = model.predict(X_test_pca)
print("Test accuracy:", accuracy_score(y_test, y_pred))
