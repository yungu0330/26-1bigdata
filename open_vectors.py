import numpy as np
import pandas as pd

vectors = np.load("output/sentence_vectors.npy")
df_vec = pd.DataFrame(vectors)
df_vec.to_csv("output/sentence_vectors.csv", index=False, encoding="utf-8-sig")

print(df_vec.head())