#Velocidad (km/h): 
#personas sanas tienen velocidades altas (por ejemplo, entre 4.8 y 6.0 km/h).
#personas mal de salud tienen velocidades moderadas (alrededor de 2.8 a 3.5 km/h).
#zombies tienen velocidades bajas (cercanas a 1.0 km/h).
#Temperatura (°C):
#Personas sanas mantienen temperatura normal (alrededor de 36 a 37 °C).
#Personas mal de salud presentan temperaturas más bajas (aproximadamente 33 a 34.5 °C).
#Zombies tienen temperatura muy baja (cercana a 30 °C).
#Frecuencia cardíaca (latidos por minuto): Ritmo cardíaco del individuo.
#Personas sanas tienen frecuencias altas (aproximadamente 65-70 latidos/min).
#Personas mal de salud presentan frecuencias reducidas (20-30 latidos/min).
#Zombies tienen frecuencia casi nula (0-0.2 latidos/min).

#Nivel de conciencia (escala 0 a 1): Representa el grado de alerta y conciencia.

#Personas sanas presentan niveles cercanos a 1.
#Personas mal de salud tienen niveles intermedios (0.35 a 0.6).
#Zombies tienen niveles muy bajos (por debajo de 0.1).


import pandas as pd #en el trabajo que postule piden
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

#leer archivo csv
df= pd.read_csv("datos2/datos2.csv")
print(df.head()) #muestra las primeras filas

#graficar muestra inicial
# Separar personas y zombies para graficar con colores distintos
personas = df[df["clase"] == "persona"]
zombies = df[df["clase"] == "zombie"]

# Crear figura 3D
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

# Graficar personas
ax.scatter(personas["velocidad"], personas["temperatura"], personas["frecuencia_card"],
           c='green', label='Persona', s=50, alpha=0.6)

# Graficar zombies
ax.scatter(zombies["velocidad"], zombies["temperatura"], zombies["frecuencia_card"],
           c='red', label='Zombie', s=50, alpha=0.6)

# Etiquetas
ax.set_xlabel('Velocidad (km/h)')
ax.set_ylabel('Temperatura (°C)')
ax.set_zlabel('Frecuencia cardíaca (latidos/min)')
ax.set_title('Personas vs Zombies (3D)')
ax.legend()
plt.show()

# Variables y etiquetas
X = df[["velocidad", "temperatura", "frecuencia_card", "nivel_conciencia"]]
y = df["clase"]

# Aplicar PCA para reducir a 2 componentes
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

# Crear DataFrame para graficar
df_pca = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
df_pca["clase"] = y

# Graficar
plt.figure(figsize=(8,6))
for clase, color in zip(["persona", "zombie"], ["green", "red"]):
    subset = df_pca[df_pca["clase"] == clase]
    plt.scatter(subset["PC1"], subset["PC2"], c=color, label=clase, alpha=0.6)

plt.xlabel("Componente Principal 1")
plt.ylabel("Componente Principal 2")
plt.title("Visualización PCA de Personas y Zombies")
plt.legend()
plt.grid(True)
plt.show()

#knn: inteligencia artificial
# =============================
# 3. CLASIFICACIÓN CON KNN
# =============================
# Dividir en entrenamiento (70%) y prueba (30%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Crear modelo KNN (con k=5 vecinos)
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# Predicciones
y_pred = knn.predict(X_test)

# Evaluación del modelo
print("\nResultados del clasificador KNN:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred))


