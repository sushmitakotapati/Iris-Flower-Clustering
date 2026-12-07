# Iris Flower Clustering

## Iris Flower Clustering using K-Means and PCA

### Project Overview
This project applies Unsupervised Machine Learning techniques to the Iris dataset using K-Means Clustering and Principal Component Analysis (PCA).

The goal is to group iris flowers into clusters based on their measurements and visualize the results.

### Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

### Dataset
- Iris Dataset (150 flower samples)
- Four numerical features:
  - Sepal Length
  - Sepal Width
  - Petal Length
  - Petal Width

### Tasks Performed
1. Loaded and explored the Iris dataset.
2. Checked for missing values.
3. Applied StandardScaler for feature scaling.
4. Implemented K-Means clustering with K = 3.
5. Displayed cluster centers.
6. Compared predicted clusters with actual species labels.
7. Visualized the clusters using Matplotlib.
8. Applied PCA to reduce four dimensions to two.
9. Calculated the explained variance ratio.

### Results

**K-Means Clustering**
- Cluster 0: 53 samples
- Cluster 1: 50 samples
- Cluster 2: 47 samples

**PCA Results**
- First Principal Component: 72.77%
- Second Principal Component: 23.03%
- Total Explained Variance: 95.80%

PCA reduced the dataset from 4 dimensions to 2 dimensions while retaining approximately 95.80% of the variance.

### Visualizations

**K-Means Clustering**

![Iris Clusters](iris_clusters.png)

**PCA Visualization**

![PCA Clusters](iris_pca.png)

### Project Files
- `main.py` – Python implementation
- `Iris.csv` – Dataset
- `iris_clusters.png` – K-Means visualization
- `iris_pca.png` – PCA visualization

### Conclusion
This project demonstrates how K-Means clustering can group Iris flowers without using their actual species labels during training. PCA helps reduce data dimensions while preserving most of the information.

### Author
AI & ML Student
