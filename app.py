from flask import Flask, render_template, request
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

app = Flask(__name__)

# Global variables to store trained model and scaler
kmeans_model = None
scaler = None

@app.route("/", methods=['GET', 'POST'])
def index():
    global kmeans_model, scaler
    
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(BASE_DIR, "Mall_Customers.csv")

    data = pd.read_csv(csv_path)

    X = data[['Age','Annual Income (k$)','Spending Score (1-100)']]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans_model = KMeans(n_clusters=5, random_state=42)
    data['Cluster'] = kmeans_model.fit_predict(X_scaled)

    plt.figure(figsize=(7,5))
    sns.scatterplot(
        x='Annual Income (k$)',
        y='Spending Score (1-100)',
        hue='Cluster',
        data=data,
        palette='Set1'
    )
    plt.savefig("static/cluster.png")
    plt.close()

    summary = data.groupby('Cluster').mean(numeric_only=True).round(1)

    prediction_result = None
    
    # Handle POST request for prediction
    if request.method == 'POST':
        try:
            age = float(request.form.get('age', 0))
            income = float(request.form.get('income', 0))
            spending = float(request.form.get('spending', 0))
            
            # Prepare data for prediction
            user_data = [[age, income, spending]]
            user_scaled = scaler.transform(user_data)
            
            # Predict cluster
            cluster = kmeans_model.predict(user_scaled)[0]
            prediction_result = f"Cluster {int(cluster)}"
        except:
            prediction_result = "Error in prediction"

    return render_template(
        "index.html",
        tables=summary.to_html(classes="table table-striped"),
        prediction_result=prediction_result
    )

if __name__ == "__main__":
    app.run(debug=True)