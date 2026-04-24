# -*- coding: utf-8 -*-
"""
Created on Thu Feb 20 11:39:06 2025

@author: gaeta
"""

# chargement des librairie nécéssaire 

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
import matplotlib.ticker as ticker


# importations de la base de données 

df = pd.read_csv(r"C:\Users\gaeta\OneDrive\Documents\L1\le_serpent\dossier\movies.csv")

###############################################Compréhension des variables####################################

print(df.head())

# Dimensions du dataframe (nombre de lignes, nombre de colonnes)
print(f"Nombre de lignes: {df.shape[0]}, Nombre de colonnes: {df.shape[1]}")


print(df.info())

print(df.describe())


#######Distribution des variables 
print(df["year"].value_counts().sort_index())
print(df["genre"].value_counts().sort_index())
print(df["rating"].value_counts().sort_index())
print(df["score"].value_counts().sort_index())
print(df["votes"].value_counts().sort_index())
print(df["director"].value_counts().sort_index())
print(df["writer"].value_counts().sort_index())
print(df["star"].value_counts().sort_index())
print(df["country"].value_counts().sort_index())
print(df["gross"].value_counts().sort_index())
print(df["company"].value_counts().sort_index())
print(df["runtime"].value_counts().sort_index())


#### compréhension de la variable year
print(df["year"].describe())

plt.figure(figsize=(10,5))
plt.hist(df["year"].dropna(), bins=50, edgecolor="black")
plt.xlabel("Année")
plt.ylabel("Nombre de films")
plt.title("Distribution des années des films")
plt.show()

df["year"].value_counts().sort_index().plot(kind="line", figsize=(10,5), marker="o")
plt.xlabel("Année")
plt.ylabel("Nombre de films")
plt.title("Évolution du nombre de films par année")
plt.show()


########## compréhension de la variable genre 
genre_counts = df["genre"].value_counts()
print(df["genre"].value_counts().sort_index())

print(df["genre"].describe())

plt.figure(figsize=(12,5))
genre_counts[:10].plot(kind="bar", color="lightcoral", edgecolor="black")  # Afficher les 10 genres les plus fréquents
plt.xlabel("Genre")
plt.ylabel("Nombre de films")
plt.title("Nombre de films par genre")
plt.xticks(rotation=45)
plt.show()

######## compréhension de la variable country 
print(df["country"].value_counts().sort_index())

# Vérifier les valeurs aberrantes
print(df["country"].describe())

country_counts = df["country"].value_counts()

plt.figure(figsize=(12,5))
country_counts[:10].plot(kind="bar", color="skyblue", edgecolor="black")  # On affiche les 10 premiers pays
plt.xlabel("Pays de production")
plt.ylabel("Nombre de films")
plt.title("Nombre de films par pays de production")
plt.xticks(rotation=45)
plt.show()


#############################################Trie croisé#######################################################
###############################################################################################################


################# Directeur - rating 
top_directors = df["director"].value_counts().head(5).index
print(top_directors)  # Vérifier les noms


df_top_directors = df[df["director"].isin(top_directors)]
print(df_top_directors.groupby("director")["score"].describe())

print(df["director"].value_counts().head(20))  # Top 20 réalisateurs les plus fréquents
df = df[df["director"] != "Directors"]


plt.figure(figsize=(10,5))
sns.boxplot(x="director", y="score", data=df_top_directors)
plt.xticks(rotation=45)
plt.xlabel("Réalisateur")
plt.ylabel("Score IMDb")
plt.title("Distribution des notes des films des 5 réalisateurs les plus fréquents")
plt.show()


plt.figure(figsize=(10,5))
df_top_directors.groupby("director")["score"].mean().sort_values().plot(kind="bar", color="skyblue")
plt.xlabel("Réalisateur")
plt.ylabel("Note moyenne")
plt.title("Note moyenne des films par réalisateur")
plt.xticks(rotation=45)
plt.show()



############################création de varaible de rentabilité##############################################


df_clean = df.dropna(subset=["budget", "gross"])
df_clean["profit"] = df_clean["gross"] - df_clean["budget"]

plt.figure(figsize=(10,5))
plt.hist(df_clean["profit"], bins=50, edgecolor="black", color="green")

plt.xlabel("Profit ($)")
plt.ylabel("Nombre de films")
plt.title("Distribution des profits des films")
plt.axvline(df_clean["profit"].mean(), color="red", linestyle="dashed", linewidth=2, label=f"Moyenne: {df_clean['profit'].mean():,.0f}$")
plt.axvline(df_clean["profit"].median(), color="blue", linestyle="dashed", linewidth=2, label=f"Médiane: {df_clean['profit'].median():,.0f}$")

plt.legend()
plt.ticklabel_format(style='plain', axis='x')  # Enlever notation scientifique
plt.show()




############## évolution du budget selon les années 
# Filtrer les budgets valides (> 0) pour éviter les erreurs
df_filtered = df[df["budget"] > 0]

# Calcul de la moyenne du budget par année
budget_trend = df_filtered.groupby("year")["budget"].mean()

# Création du graphique
plt.figure(figsize=(12,6))
sns.lineplot(x=budget_trend.index, y=budget_trend.values, marker="o")

plt.xlabel("Année")
plt.ylabel("Budget moyen ($)")
plt.title("Évolution du budget moyen des films à travers les années")
plt.grid(True)
# Transformer l'axe Y en millions
plt.gca().yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x/1e6:.0f}M'))

plt.show()



######## croisement Score et autre variable 

actor_scores = df.groupby("star")["score"].mean().sort_values(ascending=False)
print(actor_scores.head(10))  # Top 10 acteurs avec les films les mieux notés


plt.figure(figsize=(10,5))
actor_scores.head(10).plot(kind="bar", color="royalblue", edgecolor="black")
plt.xlabel("Acteur")
plt.ylabel("Score moyen")
plt.title("Top 10 acteurs avec les films les mieux notés")
plt.xticks(rotation=45)
plt.show()


company_scores = df.groupby("company")["score"].mean().sort_values(ascending=False)
print(company_scores.head(10))  # Top 10 studios avec les films les mieux notés

plt.figure(figsize=(10,5))
company_scores.head(10).plot(kind="bar", color="darkorange", edgecolor="black")
plt.xlabel("Studio")
plt.ylabel("Score moyen")
plt.title("Top 10 studios avec les films les mieux notés")
plt.xticks(rotation=45)
plt.show()


genre_scores = df.groupby("genre")["score"].mean().sort_values(ascending=False)
print(genre_scores)

plt.figure(figsize=(12,6))
genre_scores.plot(kind="bar", color="seagreen", edgecolor="black")
plt.xlabel("Genre")
plt.ylabel("Score moyen")
plt.title("Score moyen des films par genre")
plt.xticks(rotation=45)
plt.show()


plt.figure(figsize=(8,5))
sns.scatterplot(data=df, x="budget", y="score", alpha=0.5)
plt.xlabel("Budget ($)")
plt.ylabel("Score")
plt.title("Relation entre budget et score des films")
plt.xscale("log")  # Échelle logarithmique
plt.gca().xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{int(x):,}'))  # Formate en milliers/millions/milliards
plt.show()


######### budget et score 

plt.figure(figsize=(8,5))
sns.scatterplot(data=df, x="score", y="budget", alpha=0.5)
plt.xlabel("Score du film")
plt.ylabel("budget ($)")
plt.title("Relation entre score et budget des films")
plt.gca().yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{int(x):,}'))  # Formatage du revenu en milliers/millions
plt.show()



plt.figure(figsize=(8,5))
sns.regplot(data=df, x="score", y="budget", scatter_kws={'alpha':0.5}, line_kws={"color":"red"})
plt.xlabel("Score du film")
plt.ylabel("budget ($)")
plt.title("Tendance entre score et budget des films")
plt.gca().yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
plt.show()



