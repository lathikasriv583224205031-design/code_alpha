# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("C:/Users/Poppy/Downloads/code_alpha/archive (14)/Unemployment in India.csv")
print("First 5 Rows:")
print(df.head())

print("\nColumn Names:")
print(df.columns)
df.columns = df.columns.str.strip()

df.rename(columns={
    'Estimated Unemployment Rate (%)': 'Unemployment_Rate',
    'Estimated Employed': 'Employed',
    'Estimated Labour Participation Rate (%)': 'Labour_Participation_Rate'
}, inplace=True)
df['Date'] = pd.to_datetime(df['Date'])
df.dropna(inplace=True)

print("\nMissing Values:")
print(df.isnull().sum())


print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())
plt.figure(figsize=(12,6))
plt.plot(df['Date'],
         df['Unemployment_Rate'],
         marker='o')

plt.title('Unemployment Rate Over Time')
plt.xlabel('Date')
plt.ylabel('Unemployment Rate (%)')
plt.xticks(rotation=45)
plt.grid(True)
plt.show()
avg_region = df.groupby('Region')['Unemployment_Rate'].mean().sort_values(ascending=False)

plt.figure(figsize=(12,8))
sns.barplot(x=avg_region.values,
            y=avg_region.index)

plt.title('Average Unemployment Rate by Region')
plt.xlabel('Average Unemployment Rate (%)')
plt.ylabel('Region')
plt.show()
covid_data = df[df['Date'] >= '2020-03-01']

plt.figure(figsize=(12,6))
plt.plot(covid_data['Date'],
         covid_data['Unemployment_Rate'],
         color='red',
         marker='o')

plt.title('Unemployment During Covid-19')
plt.xlabel('Date')
plt.ylabel('Unemployment Rate (%)')
plt.xticks(rotation=45)
plt.grid(True)
plt.show()
df['Month'] = df['Date'].dt.strftime('%b')

monthly_avg = df.groupby('Month')['Unemployment_Rate'].mean()

month_order = ['Jan','Feb','Mar','Apr','May','Jun',
               'Jul','Aug','Sep','Oct','Nov','Dec']

monthly_avg = monthly_avg.reindex(
    [m for m in month_order if m in monthly_avg.index]
)

plt.figure(figsize=(10,5))
sns.lineplot(x=monthly_avg.index,
             y=monthly_avg.values,
             marker='o')

plt.title('Monthly Average Unemployment Rate')
plt.xlabel('Month')
plt.ylabel('Unemployment Rate (%)')
plt.grid(True)
plt.show()
heatmap_data = df.pivot_table(
    values='Unemployment_Rate',
    index='Region',
    columns='Month',
    aggfunc='mean'
)

plt.figure(figsize=(12,10))
sns.heatmap(
    heatmap_data,
    annot=True,
    cmap='YlOrRd',
    fmt='.1f'
)

plt.title('Regional Unemployment Heatmap')
plt.show()
corr_data = df[['Unemployment_Rate',
                'Employed',
                'Labour_Participation_Rate']]

plt.figure(figsize=(8,6))
sns.heatmap(
    corr_data.corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title('Correlation Matrix')
plt.show()
top10 = avg_region.head(10)

plt.figure(figsize=(10,6))
sns.barplot(
    x=top10.values,
    y=top10.index
)
plt.title('Top 10 Regions with Highest Unemployment')
plt.xlabel('Unemployment Rate (%)')
plt.ylabel('Region')
plt.show()


pre_covid = df[df['Date'] < '2020-03-01']['Unemployment_Rate'].mean()
during_covid = df[df['Date'] >= '2020-03-01']['Unemployment_Rate'].mean()

comparison = pd.DataFrame({
    'Period':['Pre-Covid','Covid Period'],
    'Rate':[pre_covid,during_covid]
})

plt.figure(figsize=(6,5))
sns.barplot(
    x='Period',
    y='Rate',
    data=comparison
)

plt.title('Pre-Covid vs Covid Unemployment Rate')
plt.ylabel('Average Unemployment Rate (%)')
plt.show()
print("\n================ PROJECT INSIGHTS ================")

print("1. Covid-19 caused a significant increase in unemployment.")
print("2. April-May 2020 recorded the highest unemployment levels.")
print("3. Some regions were affected more severely than others.")
print("4. Unemployment gradually decreased after lockdown restrictions eased.")
print("5. Labour participation rate and employment levels influence unemployment trends.")

print("\n================ POLICY RECOMMENDATIONS ================")

print("- Increase employment generation programs.")
print("- Support MSMEs and startups.")
print("- Provide skill development training.")
print("- Strengthen social welfare measures.")
print("- Promote remote and digital employment opportunities.")