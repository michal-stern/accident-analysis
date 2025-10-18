import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, confusion_matrix, mean_squared_error, r2_score

# שלב 1: טעינת נתונים
df_areas = pd.read_csv('data/-.csv')
df_accidents = pd.read_csv('data/accid_taz.csv')

# שלב 2: ניקוי נתונים
df_accidents = df_accidents.dropna(subset=['city', 'SUMACCIDEN', 'SEVER_INJ', 'DEAD'])
df_accidents['SUMACCIDEN'] = pd.to_numeric(df_accidents['SUMACCIDEN'], errors='coerce')
df_accidents['SEVER_INJ'] = pd.to_numeric(df_accidents['SEVER_INJ'], errors='coerce')
df_accidents['DEAD'] = pd.to_numeric(df_accidents['DEAD'], errors='coerce')
df_accidents = df_accidents.dropna()

# שלב 3: הפיכת שם עיר להצגה נכונה
def reverse_city_name(city):
    return city[::-1]

df_accidents['city_reversed'] = df_accidents['city'].apply(reverse_city_name)

# שלב 4: גרף – 50 הערים עם הכי הרבה תאונות
top_50 = df_accidents.sort_values('SUMACCIDEN', ascending=False).head(50)
plt.figure(figsize=(12, 6))
plt.bar(top_50['city_reversed'], top_50['SUMACCIDEN'], color='skyblue')
plt.xticks(rotation=45, ha='right')
plt.title('Number of Accidents by City')
plt.xlabel('City')
plt.ylabel('Total Accidents')
plt.tight_layout()
plt.show()

# שלב 5: גרף – ערים עם הכי הרבה פצועים קשה והרוגים
top_severe = df_accidents.groupby('city_reversed')[['SEVER_INJ', 'DEAD']].sum().sort_values(by='SEVER_INJ', ascending=False).head(10)
top_severe.plot(kind='bar', figsize=(10, 6), color=['orange', 'red'])
plt.title('Top Cities by Severe Injuries and Fatalities')
plt.xlabel('City')
plt.ylabel('Number of Casualties')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# שלב 6: בניית מודל סיווג – חיזוי חומרת תאונה
features = ['SUG_DEREH', 'MEHIRUT_MUTERET', 'TKINUT', 'ROHAV',
            'SIMUN_TIMRUR', 'TEURA', 'MEZEG_AVIR', 'PNE_KVISH',
            'SUG_EZEM', 'OFEN_HAZIYA', 'SUG_YOM', 'YOM_BASHAVUA']

X = df_areas[features]
y = df_areas['HUMRAT_TEUNA']
X = X.dropna()
y = y.loc[X.index]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# מטריצת בלבול ודוח ביצועים
conf_df = pd.DataFrame(confusion_matrix(y_test, y_pred),
    index=['Actual: Light', 'Actual: Moderate', 'Actual: Severe'],
    columns=['Predicted: Light', 'Predicted: Moderate', 'Predicted: Severe'])
print("\nConfusion Matrix:")
print(conf_df)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Light', 'Moderate', 'Severe']))

# שלב 7: חיזוי מספר תאונות – רגרסיה
df_accidents['YEARMONTH'] = df_accidents['YEARMONTH'].astype(str)
df_accidents['year'] = df_accidents['YEARMONTH'].str[:4].astype(int)
df_accidents['month'] = df_accidents['YEARMONTH'].str[4:].astype(int)

df_forecast = df_accidents[['CITYCODE', 'year', 'month', 'SUMACCIDEN']].dropna()
Xf = df_forecast[['CITYCODE', 'year', 'month']]
yf = df_forecast['SUMACCIDEN']

Xf_train, Xf_test, yf_train, yf_test = train_test_split(Xf, yf, test_size=0.2, random_state=42)
reg_model = RandomForestRegressor(n_estimators=100, random_state=42)
reg_model.fit(Xf_train, yf_train)
yf_pred = reg_model.predict(Xf_test)

print("\nForecasting Accident Count:")
print("MSE:", mean_squared_error(yf_test, yf_pred))
print("R² score:", r2_score(yf_test, yf_pred))

# תחזית ספציפית לעיר 2400 בפברואר 2026
future_df = pd.DataFrame({'CITYCODE': [2400], 'year': [2026], 'month': [2]})
future_pred = reg_model.predict(future_df)
print(f"\nForecast for City 2400, Feb 2026: {future_pred[0]:.0f} expected accidents")

# חישוב ממוצע וסטיית תקן של תאונות
mean_accidents = np.mean(df_accidents['SUMACCIDEN'])
std_accidents = np.std(df_accidents['SUMACCIDEN'])
print(f"\nStatistics: mean = {mean_accidents:.2f}, std = {std_accidents:.2f}")

# גרף קורלציה
plt.figure(figsize=(8, 5))
sns.heatmap(df_accidents[['SUMACCIDEN', 'SEVER_INJ', 'DEAD']].corr(), annot=True, cmap='coolwarm')
plt.title("Correlation between accident types")
plt.tight_layout()
plt.show()
