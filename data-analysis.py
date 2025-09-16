# Data Analysis and Visualization Assignment
# Dataset: Iris

try:
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.datasets import load_iris
except ImportError as e:
    print("Error: A required library is missing ->", e)
    print("Please install it using: pip install pandas matplotlib seaborn scikit-learn")


# -----------------------------
# Task 1: Load and Explore Data
# -----------------------------

try:
    # Load the Iris dataset
    iris = load_iris(as_frame=True)
    df = iris.frame
    df['species'] = iris.target_names[iris.target]

    print("Dataset loaded successfully.\n")

    # Show first few rows
    print("First 5 rows of the dataset:")
    print(df.head(), "\n")

    # Inspect structure and missing values
    print("Dataset Info:")
    print(df.info(), "\n")

    print("Missing Values:")
    print(df.isnull().sum(), "\n")

    # Clean the dataset (drop missing values if any)
    df = df.dropna()

except FileNotFoundError:
    print("Error: Dataset file not found.")
except Exception as e:
    print("An error occurred:", e)

# -----------------------------
# Task 2: Basic Data Analysis
# -----------------------------

print("Basic Statistics of Numerical Columns:")
print(df.describe(), "\n")

print("Mean values grouped by species:")
print(df.groupby("species").mean(), "\n")

print("Observation: Setosa species generally has smaller petal length compared to the others.\n")

# -----------------------------
# Task 3: Data Visualization
# -----------------------------

sns.set(style="whitegrid")

# 1. Line Chart: Sepal Length over Samples
plt.figure(figsize=(8,5))
plt.plot(df.index, df['sepal length (cm)'], label="Sepal Length")
plt.title("Sepal Length Trend Over Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart: Average Petal Length by Species
plt.figure(figsize=(8,5))
df.groupby("species")["petal length (cm)"].mean().plot(kind="bar", color=['skyblue','lightgreen','salmon'])
plt.title("Average Petal Length by Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram: Distribution of Sepal Width
plt.figure(figsize=(8,5))
plt.hist(df['sepal width (cm)'], bins=15, color="purple", edgecolor="black")
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot: Sepal Length vs Petal Length
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df, palette="deep")
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
