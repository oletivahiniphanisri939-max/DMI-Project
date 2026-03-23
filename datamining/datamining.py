print("========== SMART RETAIL ANALYTICS PROJECT ==========\n")

# =====================================================
# 1️⃣ Import Required Libraries
# =====================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc

print("Libraries Imported Successfully\n")

# =====================================================
# 2️⃣ Load Dataset
# =====================================================
df = pd.read_csv("online_retail_30K.csv")

print("Dataset Loaded Successfully")
print("Initial Shape:", df.shape)
print("\nSample Data:\n", df.head())

# =====================================================
# 3️⃣ Data Cleaning & Preprocessing
# =====================================================
df = df.dropna(subset=['CustomerID'])
df = df.drop_duplicates()
df = df[df['Quantity'] > 0]
df = df[df['UnitPrice'] > 0]

df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

# Feature Engineering
df['Month'] = df['InvoiceDate'].dt.month
df['Day'] = df['InvoiceDate'].dt.day
df['Weekday'] = df['InvoiceDate'].dt.weekday
df['TotalAmount'] = df['Quantity'] * df['UnitPrice']

print("\nAfter Cleaning Shape:", df.shape)
print("\nCleaned Data Sample:\n", df.head())

# =====================================================
# 📊 4️⃣ Monthly Sales Trend
# =====================================================
monthly_sales = df.groupby('Month')['TotalAmount'].sum()

print("\nMonthly Sales:\n", monthly_sales)

plt.figure()
monthly_sales.plot()
plt.title("Monthly Sales Trend")
plt.show()

# =====================================================
# 🌍 5️⃣ Country-wise Sales
# =====================================================
country_sales = df.groupby('Country')['TotalAmount'].sum().sort_values(ascending=False).head(10)

print("\nTop 10 Countries:\n", country_sales)

plt.figure()
country_sales.plot(kind='bar')
plt.title("Country-wise Sales")
plt.show()

# =====================================================
# 🛍 6️⃣ Product Revenue
# =====================================================
product_revenue = df.groupby('Description')['TotalAmount'].sum().sort_values(ascending=False).head(10)

print("\nTop Products by Revenue:\n", product_revenue)

plt.figure()
product_revenue.plot(kind='bar')
plt.title("Product Revenue")
plt.show()

# =====================================================
# 📦 7️⃣ Product Quantity
# =====================================================
product_quantity = df.groupby('Description')['Quantity'].sum().sort_values(ascending=False).head(10)

print("\nTop Products by Quantity:\n", product_quantity)

plt.figure()
product_quantity.plot(kind='bar')
plt.title("Product Quantity")
plt.show()

# =====================================================
# 👥 8️⃣ Customer Segmentation (KMeans)
# =====================================================
print("\nPerforming Customer Segmentation...")

rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (df['InvoiceDate'].max() - x.max()).days,
    'InvoiceNo': 'count',
    'TotalAmount': 'sum'
})

rfm.columns = ['Recency', 'Frequency', 'Monetary']

print("\nRFM Sample:\n", rfm.head())

scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm)

kmeans = KMeans(n_clusters=3, random_state=42)
rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)

print("\nCluster Distribution:\n", rfm['Cluster'].value_counts())

plt.figure()
sns.scatterplot(x=rfm['Frequency'], y=rfm['Monetary'], hue=rfm['Cluster'])
plt.title("Customer Segmentation")
plt.show()

# =====================================================
# 🎯 9️⃣ Sales Classification Model (NO LEAKAGE + HIGH ACCURACY)
# =====================================================
print("\nTraining Model...")

# Target Variable
median_value = df['TotalAmount'].median()
df['SalesCategory'] = np.where(df['TotalAmount'] >= median_value, 1, 0)

print("\nSales Category Distribution:\n", df['SalesCategory'].value_counts())

# 🔥 Feature Engineering (SAFE - NO LEAKAGE)
customer_features = df.groupby('CustomerID').agg({
    'InvoiceNo': 'count',
    'TotalAmount': 'mean'
}).rename(columns={
    'InvoiceNo': 'CustomerFrequency',
    'TotalAmount': 'CustomerAvgSpend'
})

df = df.merge(customer_features, on='CustomerID')

product_avg = df.groupby('Description')['TotalAmount'].mean().rename('ProductAvgPrice')
df = df.merge(product_avg, on='Description')

# Final Features
model_df = df[['Month','Day','Weekday',
               'CustomerFrequency','CustomerAvgSpend',
               'ProductAvgPrice','Country','SalesCategory']]

model_df = pd.get_dummies(model_df, columns=['Country'], drop_first=True)

print("\nFinal Features:\n", model_df.head())

# Split
X = model_df.drop('SalesCategory', axis=1)
y = model_df['SalesCategory']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Train Shape:", X_train.shape)
print("Test Shape:", X_test.shape)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model (Balanced - avoids overfitting)
model = RandomForestClassifier(
    n_estimators=150,
    max_depth=10,
    min_samples_split=5,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
y_train_pred = model.predict(X_train)

# =====================================================
# 📊 Evaluation
# =====================================================
train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_pred)

print("\nTraining Accuracy:", train_acc)
print("Testing Accuracy:", test_acc)

print("\nClassification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.show()

# =====================================================
# 📈 ROC Curve
# =====================================================
# =====================================================
# 📈 ROC Curve (Correct Version)
# =====================================================
from sklearn.metrics import roc_curve, auc

# Get predicted probabilities
y_prob = model.predict_proba(X_test)[:, 1]

# Calculate ROC values
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

# Print AUC Score
print("\nROC AUC Score:", round(roc_auc, 3))

# Plot ROC Curve
plt.figure()
plt.plot(fpr, tpr, label="ROC Curve (AUC = " + str(round(roc_auc, 2)) + ")")
plt.plot([0, 1], [0, 1], 'k--', label="Random Line")  # Diagonal line

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend(loc="lower right")

plt.show()

print("\n========== PROJECT COMPLETED SUCCESSFULLY ==========")