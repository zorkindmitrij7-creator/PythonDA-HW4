# Зоркин Дмитрий ББИ252 ВШЭ




# import kagglehub
#
# # Download latest version
# path = kagglehub.dataset_download("sakshigoyal7/credit-card-customers")
#
# print("Path to dataset files:", path)

import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

df = pd.read_csv("BankChurners.csv")

print(df.shape)
print(df.columns)
df.info()
print(df.isna().sum())

x = df["Total_Trans_Amt"]

print("Количество:", x.count())
print("Среднее:", x.mean())
print("Медиана:", x.median())
print("Мода:", x.mode())
print("Дисперсия:", x.var())
print("Стандартное отклонение:", x.std())
print("Минимум:", x.min())
print("Максимум:", x.max())
print("Размах:", x.max() - x.min())
print("Первый квартиль:", x.quantile(0.25))
print("Третий квартиль:", x.quantile(0.75))
print("Интерквартильный размах:", x.quantile(0.75) - x.quantile(0.25))
print("Асимметрия:", x.skew())
print("Эксцесс:", x.kurt())


print(df[["Customer_Age",
          "Total_Trans_Amt",
          "Total_Trans_Ct",
          "Credit_Limit"]].describe())


print(df["Gender"].value_counts())
print(df["Income_Category"].value_counts())
print(df["Education_Level"].value_counts())

print(df["Gender"].value_counts(normalize=True))
print(df["Income_Category"].value_counts(normalize=True))
print(df["Education_Level"].value_counts(normalize=True))


table = pd.crosstab(df["Gender"], df["Income_Category"])
print(table)
print(pd.crosstab(df["Gender"],
                  df["Income_Category"],
                  margins=True))
print(pd.crosstab(df["Gender"],
                  df["Income_Category"],
                  normalize="index"))


chi2, p, dof, expected = stats.chi2_contingency(table)

print("Статистика:", chi2)
print("p-value:", p)
print("Степени свободы:", dof)
print("Ожидаемые частоты:")
print(expected)
print("Минимальная ожидаемая частота:", expected.min())

if p < 0.05:
    print("Признаки статистически зависимы")
else:
    print("Статистически значимая связь не обнаружена")


print(df.groupby("Gender")["Total_Trans_Amt"].describe())
print(df.groupby("Income_Category")["Total_Trans_Amt"].mean())
print(df["Total_Trans_Ct"].corr(df["Total_Trans_Amt"]))
print(df["Total_Trans_Ct"].corr(
    df["Total_Trans_Amt"], method="spearman"
))
print(df[["Customer_Age",
          "Total_Trans_Amt",
          "Total_Trans_Ct",
          "Credit_Limit"]].corr())

plt.hist(df["Total_Trans_Amt"])
plt.show()

plt.boxplot(df["Total_Trans_Amt"])
plt.show()

plt.scatter(df["Total_Trans_Ct"], df["Total_Trans_Amt"])
plt.show()

df["Income_Category"].value_counts().plot.bar()
plt.show()


men = df[df["Gender"] == "M"]["Total_Trans_Amt"]
women = df[df["Gender"] == "F"]["Total_Trans_Amt"]
print(stats.normaltest(men).pvalue)
print(stats.normaltest(women).pvalue)


plt.hist(men)
plt.show()
plt.hist(women)
plt.show()

u, p = stats.mannwhitneyu(men, women)

print("U:", u)
print("p-value:", p)

if p < 0.05:
    print("Различия статистически значимы")
else:
    print("Статистически значимые различия не обнаружены")

print(u / (len(men) * len(women)))

