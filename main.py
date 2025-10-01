import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import numpy as np
import contextily as ctx

# Synthetic Data Generation
data = {
    'Region': ['Region A', 'Region B', 'Region C', 'Region D', 'Region E', 'Region F'],
    'Latitude': [34.0522, 37.7749, 40.7128, 47.6062, 33.4484, 36.1627],
    'Longitude': [-118.2437, -122.4194, -74.0060, -122.3321, -112.0740, -86.7816],
    'PopulationDensity': [1000, 1500, 2000, 1200, 900, 1100],
    'PovertyRate': [10, 12, 15, 8, 11, 13],
    'DiseaseCases': [50, 75, 100, 60, 45, 65]
}

df = pd.DataFrame(data)

# Create a GeoDataFrame
gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.Longitude, df.Latitude), crs="EPSG:4326")

# Data Preprocessing
X = df[['PopulationDensity', 'PovertyRate', 'Latitude', 'Longitude']]
y = df['DiseaseCases']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model Training
model = LinearRegression()
model.fit(X_train, y_train)

# Model Evaluation
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse}")

# Prediction for a new region (example)
new_region = pd.DataFrame({
    'PopulationDensity': [1300],
    'PovertyRate': [9],
    'Latitude': [39.9526],
    'Longitude': [-75.1652]
})

predicted_cases = model.predict(new_region)[0]
print(f"Predicted Disease Cases for New Region: {predicted_cases}")

# Spatial Visualization
gdf = gdf.to_crs(epsg=3857)  # Web Mercator projection for basemap compatibility

fig, ax = plt.subplots(figsize=(10, 10))
gdf.plot(ax=ax, column='DiseaseCases', legend=True, cmap='viridis', markersize=df['DiseaseCases'] * 5)
ctx.add_basemap(ax, source=ctx.providers.OpenStreetMap.Mapnik)
ax.set_title('Disease Spread Visualization')
ax.set_axis_off()
plt.show()