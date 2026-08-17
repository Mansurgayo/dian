import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
DIABETES_PATH = os.path.join(DATA_DIR, 'diabetes.csv')
COFFEE_PATH = os.path.join(DATA_DIR, 'gerai_kopi.csv')

def load_diabetes_data():
    """Memuat dan membersihkan dataset Diabetes."""
    if not os.path.exists(DIABETES_PATH):
        raise FileNotFoundError(f"File {DIABETES_PATH} tidak ditemukan.")
    df = pd.read_csv(DIABETES_PATH)
    return df

def train_diabetes_models():
    """
    Melatih 3 model klasifikasi (KNN, Naive Bayes, Decision Tree) pada dataset Diabetes.
    Mengembalikan dictionary berisi model, scaler, metrics, dan confusion matrix.
    """
    df = load_diabetes_data()
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'Naïve Bayesian': GaussianNB(),
        'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=5)
    }
    
    results = {}
    
    for name, model in models.items():
        if name in ['KNN', 'Naïve Bayesian']:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        
        results[name] = {
            'model': model,
            'metrics': {
                'Akurasi': acc,
                'Precision': prec,
                'Recall': rec,
                'F1-Score': f1
            },
            'confusion_matrix': cm
        }
        
    return results, scaler, X_test, y_test

def predict_diabetes(model_name, results_dict, scaler, feature_dict):
    """Memprediksi status diabetes pasien berdasarkan input fitur."""
    features = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
    input_data = np.array([[feature_dict[f] for f in features]])
    
    model = results_dict[model_name]['model']
    
    if model_name in ['KNN', 'Naïve Bayesian']:
        input_data_scaled = scaler.transform(input_data)
        pred = model.predict(input_data_scaled)[0]
        prob = model.predict_proba(input_data_scaled)[0]
    else:
        pred = model.predict(input_data)[0]
        prob = model.predict_proba(input_data)[0]
        
    return pred, prob

def load_coffee_data():
    """Memuat dataset Gerai Kopi."""
    if not os.path.exists(COFFEE_PATH):
        raise FileNotFoundError(f"File {COFFEE_PATH} tidak ditemukan.")
    df = pd.read_csv(COFFEE_PATH)
    return df

def train_coffee_clustering(n_clusters=3):
    """
    Melakukan K-Means Clustering pada data gerai kopi.
    Mengembalikan df dengan label klaster, model kmeans, scaler, dan pemetaan zona sepi/ramai.
    """
    df = load_coffee_data()
    features = ['x', 'y', 'population_density', 'traffic_flow', 'competitor_count', 'is_commercial']
    X = df[features]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df['Cluster'] = kmeans.fit_predict(X_scaled)
    
    # Analisis profil klaster untuk menentukan mana zona sepi dan zona ramai
    cluster_profile = df.groupby('Cluster')[['population_density', 'traffic_flow', 'competitor_count', 'is_commercial']].mean()
    
    # Skor Potensi = (Kepadatan Penduduk + Traffic Flow) / (Jumlah Kompetitor + 1)
    scores = (cluster_profile['population_density'] + cluster_profile['traffic_flow']) / (cluster_profile['competitor_count'] + 1)
    
    # Klaster dengan skor terendah dinobatkan sebagai "Zona Sepi", tertinggi "Zona Ramai", sisanya "Zona Sedang"
    sorted_clusters = scores.sort_values().index.tolist()
    
    zone_mapping = {}
    if n_clusters == 3:
        zone_mapping[sorted_clusters[0]] = 'Zona Sepi (Potensi Rendah)'
        zone_mapping[sorted_clusters[1]] = 'Zona Sedang (Potensi Sedang)'
        zone_mapping[sorted_clusters[2]] = 'Zona Ramai (Potensi Tinggi)'
    else:
        for idx, clist in enumerate(sorted_clusters):
            if idx == 0:
                zone_mapping[clist] = 'Zona Sepi (Potensi Rendah)'
            elif idx == len(sorted_clusters) - 1:
                zone_mapping[clist] = 'Zona Ramai (Potensi Tinggi)'
            else:
                zone_mapping[clist] = f'Zona Klaster {clist}'
                
    df['Zone_Status'] = df['Cluster'].map(zone_mapping)
    
    return df, kmeans, scaler, zone_mapping, cluster_profile

def predict_coffee_zone(kmeans, scaler, zone_mapping, x, y, pop_density, traffic, competitor, is_commercial):
    """Memprediksi klaster dan zona untuk gerai kopi baru."""
    input_data = np.array([[x, y, pop_density, traffic, competitor, is_commercial]])
    input_scaled = scaler.transform(input_data)
    
    cluster_pred = kmeans.predict(input_scaled)[0]
    zone_pred = zone_mapping.get(cluster_pred, f"Klaster {cluster_pred}")
    
    return cluster_pred, zone_pred
