# IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, mean_absolute_error
from sklearn.decomposition import PCA
import statsmodels.api as sm

sns.set_theme(style="whitegrid")

# LOAD DATASET
PATH = r"C:/Users/LENOVO/Downloads/U.S._Chronic_Disease_Indicators.csv"
df = pd.read_csv(PATH)
print("Dataset Loaded:", df.shape)

# DATA PREPROCESSING
df.dropna(axis=1, how='all', inplace=True)
df["DataValue"] = pd.to_numeric(df["DataValue"], errors="coerce")
numeric_cols = df.select_dtypes(include=np.number).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
df.fillna(df.mode().iloc[0], inplace=True)

# Encode categorical columns
le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col])

print("Preprocessing Done")

# FEATURE & TARGET
X = df.drop(columns=["DataValue"])
y = df["DataValue"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# SPLIT DATA
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# SIMPLE LINEAR REGRESSION (using first numeric feature)
X_simple = X_scaled[:, 0].reshape(-1, 1)
X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
    X_simple, y, test_size=0.2, random_state=42
)
lr_simple = LinearRegression()
lr_simple.fit(X_train_s, y_train_s)
y_pred_s = lr_simple.predict(X_test_s)

# MULTIPLE LINEAR REGRESSION
lr_multi = LinearRegression()
lr_multi.fit(X_train, y_train)
y_pred_multi = lr_multi.predict(X_test)

# POLYNOMIAL REGRESSION (degree 2)
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X_scaled)
X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
    X_poly, y, test_size=0.2, random_state=42
)
lr_poly = LinearRegression()
lr_poly.fit(X_train_p, y_train_p)
y_pred_poly = lr_poly.predict(X_test_p)

# LOGISTIC REGRESSION (Classification)
y_class = (y > y.median()).astype(int)
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_scaled, y_class, test_size=0.2, random_state=42
)
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train_c, y_train_c)
y_pred_c = log_reg.predict(X_test_c)

# DECISION TREE
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train_c, y_train_c)

# NAIVE BAYES
nb = GaussianNB()
nb.fit(X_train_c, y_train_c)

# K-MEANS CLUSTERING
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

# =====================================================
# PLOTS AND CREATIVE VISUALS
# =====================================================

# GRAPH 1: SCATTER PLOT
plt.figure(figsize=(6,4))
plt.scatter(df[numeric_cols[0]], df["DataValue"], alpha=0.6)
plt.title("Graph 1: Scatter Plot (EDA)")
plt.xlabel("Feature")
plt.ylabel("DataValue")
plt.show()

# GRAPH 2: CORRELATION HEATMAP
plt.figure(figsize=(8,5))
sns.heatmap(df[numeric_cols[:10]].corr(), cmap="coolwarm", annot=False)
plt.title("Graph 2: Correlation Heatmap")
plt.show()



# VIOLIN PLOT
plt.figure(figsize=(6,4))
sns.violinplot(x=df[numeric_cols[0]], y=df["DataValue"], inner='quartile', color='lightgreen')
plt.title(f"Violin Plot: {numeric_cols[0]} vs DataValue")
plt.show()

# PAIRPLOT
sns.pairplot(df[numeric_cols[:5]], diag_kind='kde', plot_kws={'alpha':0.5})
plt.suptitle("Pairplot of First 5 Numeric Features", y=1.02)
plt.show()

# RESIDUALS PLOT (Multiple Linear Regression)
residuals = y_test - y_pred_multi
plt.figure(figsize=(6,4))
sns.scatterplot(x=y_pred_multi, y=residuals, alpha=0.6)
plt.axhline(0, color='red', linestyle='--')
plt.title("Residuals vs Predicted (Multiple Linear Regression)")
plt.xlabel("Predicted")
plt.ylabel("Residuals")
plt.show()

# FEATURE IMPORTANCE COMPARISON (Decision Tree vs Logistic Regression)
dt_importance = dt.feature_importances_
lr_coef = np.abs(log_reg.coef_[0])
plt.figure(figsize=(8,4))
plt.plot(range(len(dt_importance)), dt_importance, 'o-', label="Decision Tree")
plt.plot(range(len(lr_coef)), lr_coef, 's-', label="Logistic Regression Coef")
plt.title("Feature Importance Comparison")
plt.xlabel("Feature Index")
plt.ylabel("Importance / Coefficient")
plt.legend()
plt.show()

# K-MEANS 3D PCA PLOT
pca = PCA(n_components=3)
X_pca = pca.fit_transform(X_scaled)
fig = plt.figure(figsize=(7,5))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(X_pca[:,0], X_pca[:,1], X_pca[:,2], c=clusters, cmap='viridis', s=50, alpha=0.6)
ax.set_title("K-Means Clustering (3D PCA Projection)")
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_zlabel("PC3")
plt.show()

# STRONG CORRELATIONS HEATMAP
plt.figure(figsize=(8,6))
corr = df[numeric_cols].corr()
strong_corr = corr[(corr > 0.5) | (corr < -0.5)]
sns.heatmap(strong_corr, annot=True, cmap='coolwarm', center=0)
plt.title("Strong Correlations Heatmap (> |0.5|)")
plt.show()

# ACTUAL VS PREDICTED (Polynomial Regression)
plt.figure(figsize=(6,4))
plt.scatter(y_test_p, y_pred_poly, alpha=0.6, color='orange')
plt.plot([y_test_p.min(), y_test_p.max()], [y_test_p.min(), y_test_p.max()], 'r--')
plt.title("Polynomial Regression (Actual vs Predicted)")
plt.xlabel("Actual DataValue")
plt.ylabel("Predicted DataValue")
plt.show()

# K-MEANS CLUSTER DISTRIBUTION
cluster_counts = pd.Series(clusters).value_counts().sort_index()
plt.figure(figsize=(6,4))
sns.barplot(x=cluster_counts.index, y=cluster_counts.values, palette='viridis')
plt.title("K-Means Cluster Distribution")
plt.xlabel("Cluster")
plt.ylabel("Number of Records")
plt.show()

# HEATMAP OF DATAVALUE ACROSS TOP 10 STATES
if 'LocationAbbr' in df.columns:
    top_states = df.groupby('LocationAbbr')["DataValue"].mean().sort_values(ascending=False).head(10)
    plt.figure(figsize=(8,4))
    sns.heatmap(top_states.values.reshape(-1,1), annot=True, yticklabels=top_states.index, cmap="YlOrRd", cbar=True)
    plt.title("Average DataValue Across Top 10 States")
    plt.show()

# =====================================================
# METRICS OUTPUT
# =====================================================
print("\nSimple Linear Regression Metrics:")
print("MAE:", mean_absolute_error(y_test_s, y_pred_s))
print("MSE:", mean_squared_error(y_test_s, y_pred_s))
print("RMSE:", np.sqrt(mean_squared_error(y_test_s, y_pred_s)))
print("R2:", r2_score(y_test_s, y_pred_s))

print("\nMultiple Linear Regression Metrics:")
print("MAE:", mean_absolute_error(y_test, y_pred_multi))
print("MSE:", mean_squared_error(y_test, y_pred_multi))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_multi)))
print("R2:", r2_score(y_test, y_pred_multi))

print("\nPolynomial Regression (Degree 2) Metrics:")
print("MAE:", mean_absolute_error(y_test_p, y_pred_poly))
print("MSE:", mean_squared_error(y_test_p, y_pred_poly))
print("RMSE:", np.sqrt(mean_squared_error(y_test_p, y_pred_poly)))
print("R2:", r2_score(y_test_p, y_pred_poly))

print("\nLogistic Regression Accuracy:", accuracy_score(y_test_c, y_pred_c))
print("Naive Bayes Accuracy:", accuracy_score(y_test_c, nb.predict(X_test_c)))

print("\nOLS Summary:")
X_sm = sm.add_constant(X_scaled)
ols_model = sm.OLS(y, X_sm).fit()
print(ols_model.summary())

print("\n✅ ALL MODELS EVALUATED AND PLOTS DISPLAYED SUCCESSFULLY")
