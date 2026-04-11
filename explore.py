import pandas as pd

df=pd.read_csv("data/resume_data.csv")
# print(df.head())

data_skills =df["skills"]
data_roles=df["role_positions"]

# print(data_skills.value_counts().head(10))
# print(data_skills.value_counts())
# print(data_skills.shape)   
# print(data_roles.value_counts())
print(data_roles[45],data_skills[45])
