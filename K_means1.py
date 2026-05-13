import numpy as np 
import matplotlib.pyplot as plt

#Fonctions secondaires

def distance_euclidienne(X, centroides): 
    return np.linalg.norm(X[:, np.newaxis] - centroides, axis=2)
# np.linalg.norm calcule la norme euclidienne entre chaque point de X et chaque centroïde, en utilisant l'argument axis=2 pour spécifier
# que nous voulons calculer la norme le long de la troisième dimension (celle des features).
#np.newaxis est utilisé pour ajouter une nouvelle dimension à X, ce qui permet de faire le calcul
#de distance entre chaque point et chaque centroïde de manière vectorisée.

def distance_manhattan(X, centroides):
    return np.abs(X[:, np.newaxis] - centroides).sum(axis=2)

def distance_tchebychev(X, centroides):
    # Tchebychev est le maximum des différences absolues
    return np.abs(X[:, np.newaxis] - centroides).max(axis=2)
 
"""Méthode du coude 
Ici , on va calculer l'inertie pour différentes valeurs de k afin de déterminer le k optimal
"""

def méthode_coude(X, k_max=10): 
    inerties = [] # Liste pour stocker les inerties pour chaque k
    ks = list(range(1, k_max + 1))
    
    for k in ks: 
        # Initialisation aléatoire des centroïdes
        centroides = X[np.random.choice(X.shape[0], k, replace=False)]
        
        for _ in range(100): 
            # Calcul des distances et assignation
           
            distances = distance_euclidienne(X, centroides)
            clusters = np.argmin(distances, axis=1)
            
            # Mise à jour des centroïdes
            nouv_centro = calculer_centroides(clusters, X, k, centroides)
            
            if np.allclose(centroides, nouv_centro): # Utilise allclose pour les flottants
                break
            centroides = nouv_centro
            
        # Calcul de l'inertie finale pour ce k
        inertie = 0
        for i in range(k): # pour chaque k, on calcule l'inertie
            if np.sum(clusters == i) > 0: #pour  éviter les clusters vides
                inertie += np.sum((X[clusters == i] - centroides[i])**2)
        inerties.append(inertie)

    # Cela nous permet de trouver le k optimal en utilisant la méthode de la distance des droites
    k_optimal = retrouver_coude(ks, inerties)
    
    return k_optimal

def retrouver_coude(ks, inerties):
    """Cette fonction trace une droite entre le premier et le dernier point 
    puis cherche le point le plus éloigné de cette droite """
    ks = np.array(ks)
    inerties = np.array(inerties)
    
    x1, y1 = ks[0], inerties[0]
    x2, y2 = ks[-1], inerties[-1]
    
    distances = []
    for i in range(len(ks)):
        x0, y0 = ks[i], inerties[i]
        # Formule de la distance d'un point à une droite Ax + By + C = 0
        num = abs((y2 - y1) * x0 - (x2 - x1) * y0 + x2 * y1 - y2 * x1) 
        den = np.sqrt((y2 - y1)**2 + (x2 - x1)**2)
        distances.append(num / den)
    
    return int(ks[np.argmax(distances)])

def initialiser_centroides(X, k):
    n_echantillons, _ = X.shape
    idx = np.random.choice(n_echantillons, 1, replace=False)[0]
    centroides = [X[idx]]

    for _ in range(k - 1):
        # Recalcule les distances vers le centroïde le plus proche à chaque étape
        distances = distance_euclidienne(X, np.array(centroides))
        dist_min = distances.min(axis=1)  # Distance au centroïde le plus proche
        # Choisit le point le plus éloigné (déterministe) ou proportionnel (stochastique)
        prochain = np.argmax(dist_min)
        centroides.append(X[prochain])

    return np.array(centroides)

def calculer_centroides(clusters_labels, X, k, anciens_centroides):
    centroides = [] 
    for i in range(k):
        points_du_cluster = X[clusters_labels == i]
        centroid = np.mean(points_du_cluster, axis=0) if len(points_du_cluster) > 0 \
            else anciens_centroides[i]
        centroides.append(centroid)
    return np.array(centroides)

def calcul_silhouette_score(X, clusters):
    n_echantillons = len(X)
    scores = []
    
    # On récupère les identifiants uniques des clusters 
    labels_uniques = np.unique(clusters)
    
    for i in range(n_echantillons):
        point_actuel = X[i]
        label_actuel = clusters[i]
        
        # 1. Calcul de a(i) : Moyenne des distances dans le même cluster
        points_meme_cluster = X[clusters == label_actuel]
        if len(points_meme_cluster) > 1:
            # On exclut le point lui-même de la moyenne (distance 0)
            dist_interne = np.linalg.norm(points_meme_cluster - point_actuel, axis=1)
            a_i = np.sum(dist_interne) / (len(points_meme_cluster) - 1)
        else:
            a_i = 0
            
        # 2. Calcul de b(i) : Moyenne des distances vers le cluster "voisin le plus proche"
        dist_externes_moyennes = []
        for label_autre in labels_uniques:
            if label_autre == label_actuel:
                continue
            
            points_autre_cluster = X[clusters == label_autre]
            dist_externe = np.mean(np.linalg.norm(points_autre_cluster - point_actuel, axis=1))
            dist_externes_moyennes.append(dist_externe)
            
        b_i = min(dist_externes_moyennes) if dist_externes_moyennes else 0
        
        # 3. Calcul du score s(i)
        if a_i == 0 and b_i == 0:
            s_i = 0
        else:
            s_i = (b_i - a_i) / max(a_i, b_i)
        
        scores.append(s_i)
        
        
    
    return scores

def silhouette_score_global(X,clusters):
    # Le score global est la moyenne de tous les s(i)
    scores= calcul_silhouette_score(X, clusters)
    score_global = np.mean(scores)
    return score_global
    

    
 
        
    
class K_Means : 
    #Initialisation du K_means
    def __init__ (self ,k=None, max_iter=100 , métrique= "e"):
        self.k = k
        self.max_iter = max_iter
        if métrique not in ["e", "m", "t"]:
            raise ValueError("Métrique invalide. Choisir 'e', 'm' ou 't'.")
        self.métrique = métrique
        self.centroides = None 
        self.clusters = None
        
    def fit(self , X  ):
        if self.k is None:
            self.k= méthode_coude(X)
        self.centroides = initialiser_centroides(X , self.k)
        for i in range (self.max_iter):
            if self.métrique == "e":
                distances = distance_euclidienne(X , self.centroides)
            elif self.métrique == "m":
                distances = distance_manhattan(X , self.centroides)
            else:
                distances = distance_tchebychev(X , self.centroides)
            self.clusters = np.argmin(distances , axis=1)
            anciens_centroides = self.centroides.copy()
            self.centroides = calculer_centroides(self.clusters, X, self.k , anciens_centroides)
            
            # Vérification de convergence avec distance euclidienne
            if np.allclose(anciens_centroides, self.centroides):
                print(f"Convergence atteinte à l'itération {i}")
                break
            
    
    
    
    def predict(self, X):           
        if self.métrique == "e":    
            distances = distance_euclidienne(X , self.centroides)
        elif self.métrique == "m":
            distances = distance_manhattan(X , self.centroides)
        else:
            distances = distance_tchebychev(X , self.centroides)
        
        clusters_assignés = np.argmin(distances, axis=1) 
        return clusters_assignés
    
    def silhouette_score(self, X):
        score = calcul_silhouette_score(X, self.clusters)
        score_global = np.mean(score)
        print(f"Score de silhouette : {score}")
        print(f"Score de silhouette global : {score_global}")
        
    