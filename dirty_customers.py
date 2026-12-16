# Зоркин Дмитрий ББИ252 ВШЭ




import pandas as pd

df = pd.read_csv("dirty_customers.csv")

# print(df.head())
# print(df.tail())
# print(df.shape)
# print(df.columns)
# print(df.dtypes)
# df.info()
#
# print(df.isna().sum())
# print(df.isna().mean() * 100)
# print(df.duplicated().sum())
# print()
# print(df["account_status"].unique())
# print(df["country"].unique())
# print(df["age"].unique())
# print(df["region"].unique())
# print(df["notes"].unique())
# print()
# print(df["account_status"].value_counts())
# print(df["country"].value_counts())
# print(df["region"].value_counts())


# Начало работы с датасетом)

print(df.shape)
df.info()
print(df.isna().sum())
print(df.duplicated().sum())


df = df.drop_duplicates()
df = df.reset_index(drop=True)
print(df.shape)
print(df.duplicated().sum())
print(df["customer_id"].nunique())


print(df["unused_flag"].isna().sum())
df = df.drop(columns="unused_flag")


df = df.replace(["?", "-", "none", "unknown"], pd.NA)
df = df.replace(r"^\s*$", pd.NA, regex=True)
print(df.isna().sum())


print(df["full_name"].unique())
df["full_name"] = df["full_name"].str.strip()
df["full_name"] = df["full_name"].str.replace(r"\s+", " ", regex=True)
df["full_name"] = df["full_name"].str.title()
print(df["full_name"].unique())


df["full_name"] = df["full_name"].replace({
    "Alice Johnso": "Alice Johnson",
    "Bob Smit": "Bob Smith",
    "Carol Whit": "Carol White",
    "David Brow": "David Brown",
    "Eve Davi": "Eve Davis",
    "Frank Mille": "Frank Miller",
    "Grace Wilso": "Grace Wilson",
    "Hank Moor": "Hank Moore",
    "Ivy Taylo": "Ivy Taylor",
    "Jack Anderso": "Jack Anderson"
})
print(df["full_name"].nunique())


print(df["account_status"].value_counts())
df["account_status"] = df["account_status"].str.strip().str.lower()
print(df["account_status"].value_counts())


print(df["country"].unique())
df["country"] = df["country"].str.strip().str.lower()


df["country"] = df["country"].replace({
    "usa": "United States",
    "u.s.a.": "United States",
    "united states": "United States",
    "uk": "United Kingdom",
    "united kingdom": "United Kingdom"
})
print(df["country"].value_counts())


df["age"] = pd.to_numeric(df["age"], errors="coerce")
print(df["age"].describe())
df.loc[~df["age"].between(0, 120), "age"] = pd.NA

df["age"] = df["age"].astype("Int64")
print(df["age"].describe())
print(df["age"].isna().sum())


df["order_amount"] = pd.to_numeric(df["order_amount"], errors="coerce")
print(df["order_amount"].describe())

df.loc[df["order_amount"] < 0, "order_amount"] = pd.NA

q1 = df["order_amount"].quantile(0.25)
q3 = df["order_amount"].quantile(0.75)
iqr = q3 - q1
upper = q3 + 1.5 * iqr
print(upper)

print((df["order_amount"] > upper).sum())
df.loc[df["order_amount"] > upper, "order_amount"] = pd.NA
print(df["order_amount"].describe())


dates = df["signup_date"]
d1 = pd.to_datetime(dates, format="%Y-%m-%d", errors="coerce")
d2 = pd.to_datetime(dates, format="%d-%m-%Y", errors="coerce")
d3 = pd.to_datetime(dates, format="%m/%d/%Y", errors="coerce")
d4 = pd.to_datetime(dates, format="%B %d, %Y", errors="coerce")
df["signup_date"] = d1.fillna(d2).fillna(d3).fillna(d4)
print(df["signup_date"])
print(df["signup_date"].isna().sum())


df["email"] = df["email"].str.strip()
print(df["email"].isna().sum())
valid = df["email"].str.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", na=False)
print(df.loc[~valid & df["email"].notna(), "email"])


print(df["notes"].value_counts())
df["notes"] = df["notes"].replace({
    "ReciÃ©ved partial refund": "Received partial refund",
    "�� corrupted note �": pd.NA,
    "lorem ipsum dolor sit amet": pd.NA,
    "sample": pd.NA,
    "test": pd.NA
})
print(df["notes"].value_counts())


print(df.isna().sum())
df["age"] = df["age"].fillna(df["age"].median())
df["order_amount"] = df["order_amount"].fillna(df["order_amount"].median())


print(df["region"].value_counts())
print(df["region"].value_counts(normalize=True) * 100)


print(df.shape)
df.info()
print(df.isna().sum())
print(df.duplicated().sum())
print(df["customer_id"].nunique())
print(df[["age", "order_amount"]].describe())

