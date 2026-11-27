import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score, precision_score, f1_score, ConfusionMatrixDisplay

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

# 1. Doc va kham pha du lieu
dataset = pd.read_csv("Bank Customer Churn Prediction.csv")

print("Kich thuoc dataset:", dataset.shape)
print("Gia tri bi thieu:\n", dataset.isnull().sum())
print("Phan phoi churn:\n", dataset["churn"].value_counts())

sns.countplot(x="churn", hue="churn", data=dataset, palette="coolwarm", legend=False)
plt.title("Phan phoi khach hang roi bo (Churn)")
plt.xlabel("0: O lai | 1: Roi bo")
plt.ylabel("So luong khach hang")
plt.show()

# 2. Tien xu ly du lieu
le = LabelEncoder()
dataset["country"] = le.fit_transform(dataset["country"])
dataset["gender"] = le.fit_transform(dataset["gender"])

X = dataset.drop(["customer_id", "churn"], axis=1)
y = dataset["churn"]

# Chia 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Chuan hoa du lieu (dung cho Logistic Regression, KNN va SVM)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Khai bao danh sach 6 mo hinh
models = {
    "Random Forest": RandomForestClassifier(random_state=42),
    "Logistic Regression": LogisticRegression(random_state=42),
    "Naive Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVM": SVC(kernel="rbf", random_state=42),
}

ket_qua = []

# 4. Chay vong lap huan luyen va danh gia tung mo hinh
for ten, model in models.items():
    # Logistic Regression, KNN va SVM dung du lieu da scale
    if ten in ["Logistic Regression", "KNN", "SVM"]:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    # Tinh 4 chi so danh gia
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"\n--- {ten} ---")
    print("Accuracy:", acc)
    print("Precision:", prec)
    print("Recall:", rec)
    print("F1 Score:", f1)

    ket_qua.append({
        "Model": ten,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1 Score": f1,
    })

    # Ve Confusion Matrix cho mo hinh hien tai
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Not Churn", "Churn"])
    disp.plot(cmap="coolwarm")
    plt.title(f"Confusion Matrix - {ten}")
    plt.show()

# 5. In bang tong ket va ve bieu do so sanh 6 mo hinh
df_ket_qua = pd.DataFrame(ket_qua)
print("\nBang tong ket:")
print(df_ket_qua)

df_ket_qua.set_index("Model").plot(kind="bar", figsize=(10, 5))
plt.title("So sanh hieu nang 6 mo hinh")
plt.ylabel("Diem so")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
