"""Generate the 15 historical EDA plots from the local city_day.csv file."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def main():
    df = pd.read_csv("city_day.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    if df["City"].nunique() < 2:
        raise ValueError("The city comparison needs at least two cities.")
    numeric = df.select_dtypes(include="number").columns
    df[numeric] = df[numeric].fillna(df[numeric].mean())
    df = df.sort_values("Date", kind="stable")

    # viz1
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        df[["PM2.5", "PM10", "NO2", "CO", "SO2", "O3"]].corr(),
        annot=True,
        cmap="coolwarm",
    )
    plt.title("1. Correlation Between Pollutants")
    plt.savefig("viz1_heatmap.png")
    plt.close()

    # viz2:
    plt.figure(figsize=(8, 5))
    sns.histplot(df["PM2.5"], bins=50, kde=True, color="purple")
    plt.title("2. Distribution of PM2.5 Levels")
    plt.savefig("viz2_histogram.png")
    plt.close()

    # viz3:
    plt.figure(figsize=(8, 5))
    sns.boxplot(x=df["AQI"], color="orange")
    plt.title("3. Boxplot of Air Quality Index (AQI)")
    plt.savefig("viz3_boxplot.png")
    plt.close()

    # viz4:
    plt.figure(figsize=(8, 5))
    sns.scatterplot(x=df["NO2"], y=df["PM2.5"], alpha=0.3)
    plt.title("4. NO2 vs PM2.5 Concentration")
    plt.savefig("viz4_scatter.png")
    plt.close()

    # viz5:
    city_name = df["City"].unique()[0]
    subset = df[df["City"] == city_name]
    plt.figure(figsize=(12, 5))
    plt.plot(subset["Date"], subset["PM2.5"], label="PM2.5")
    plt.title(f"5. PM2.5 Trends Over Time ({city_name})")
    plt.legend()
    plt.savefig("viz5_linechart.png")
    plt.close()

    # viz6:
    avg_aqi = df.groupby("City")["AQI"].mean().sort_values(ascending=False).head(10)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=avg_aqi.values, y=avg_aqi.index, color="teal")
    plt.title("6. Top 10 Polluted Cities (Avg AQI)")
    plt.savefig("viz6_barchart.png")
    plt.close()

    # viz7:
    sns.pairplot(
        df[["PM2.5", "NO2", "SO2", "O3"]].sample(min(500, len(df)), random_state=42)
    )
    plt.savefig("viz7_pairplot.png")
    plt.close()

    # viz8:
    plt.figure(figsize=(8, 5))
    sns.violinplot(x=df["AQI"], color="cyan")
    plt.title("8. Density Distribution of AQI")
    plt.savefig("viz8_violin.png")
    plt.close()

    # viz9:
    df["Month"] = df["Date"].dt.month
    monthly_avg = df.groupby("Month")["PM2.5"].mean()
    plt.figure(figsize=(8, 5))
    monthly_avg.plot(kind="bar", color="green")
    plt.title("9. Average PM2.5 Levels by Month (Seasonality)")
    plt.xlabel("Month (1=Jan, 12=Dec)")
    plt.savefig("viz9_seasonality.png")
    plt.close()

    def categorize_aqi(x):
        if x <= 50:
            return "Good"
        elif x <= 100:
            return "Moderate"
        else:
            return "Poor"

    aqi_cats = df["AQI"].apply(categorize_aqi).value_counts()
    plt.figure(figsize=(6, 6))
    plt.pie(
        aqi_cats,
        labels=aqi_cats.index,
        autopct="%1.1f%%",
        colors=["red", "yellow", "green"],
    )
    plt.title("10. Proportion of Air Quality Days")
    plt.savefig("viz10_piechart.png")
    plt.close()

    # Extract day name and create a weekend boolean tag
    df["DayOfWeek"] = df["Date"].dt.day_name()
    df["IsWeekend"] = df["DayOfWeek"].isin(["Saturday", "Sunday"])

    # viz11
    plt.figure(figsize=(8, 6))
    sns.boxplot(x="IsWeekend", y="PM2.5", data=df, color="skyblue")
    plt.xticks([0, 1], ["Weekday (Mon-Fri)", "Weekend (Sat-Sun)"])
    plt.title("11. PM2.5 Levels: Weekday vs. Weekend")
    plt.ylabel("PM2.5 Concentration")
    plt.savefig("viz11_weekend_vs_weekday.png")
    plt.close()

    df["Year"] = df["Date"].dt.year
    yearly_avg = df.groupby("Year")["AQI"].mean()

    # viz12
    plt.figure(figsize=(10, 6))
    # Using a line plot with markers to show the progression
    sns.lineplot(
        x=yearly_avg.index,
        y=yearly_avg.values,
        marker="o",
        color="darkred",
        linewidth=2,
    )
    plt.title("12. Average Annual AQI Trend (2015-2020)")
    plt.ylabel("Average AQI")
    plt.xlabel("Year")
    plt.grid(True, linestyle="--")
    plt.savefig("viz12_yearly_trend.png")
    plt.close()

    # Find the two most frequent cities in the dataset
    top_2_cities = df["City"].value_counts().head(2).index.tolist()
    city_A_name = top_2_cities[0]
    city_B_name = top_2_cities[1]

    # Create subsets
    city_A = df[df["City"] == city_A_name]
    city_B = df[df["City"] == city_B_name]

    # viz13
    plt.figure(figsize=(14, 6))
    plt.plot(
        city_A.set_index("Date")["AQI"].resample("ME").mean(),
        label=city_A_name,
        color="blue",
        alpha=0.7,
    )
    plt.plot(
        city_B.set_index("Date")["AQI"].resample("ME").mean(),
        label=city_B_name,
        color="red",
        alpha=0.7,
    )
    plt.title(f"13. Monthly Average AQI Comparison: {city_A_name} vs. {city_B_name}")
    plt.ylabel("Monthly Average AQI")
    plt.legend()
    plt.savefig("viz13_city_comparison.png")
    plt.close()

    # viz14
    plt.figure(figsize=(9, 6))
    sns.kdeplot(df["NO2"], fill=True, color="green")
    plt.title("14. Density Distribution of Nitrogen Dioxide (NO2)")
    plt.xlabel("NO2 Concentration")
    plt.xlim(0, df["NO2"].quantile(0.99))
    plt.savefig("viz14_no2_kde.png")
    plt.close()

    # viz15
    plt.figure(figsize=(8, 6))
    plt.hexbin(x=df["PM2.5"], y=df["PM10"], gridsize=40, cmap="inferno", mincnt=1)
    plt.colorbar(label="Count of Observations")
    plt.title("15. Hexbin Density: PM2.5 vs. PM10")
    plt.xlabel("PM2.5")
    plt.ylabel("PM10")
    plt.xlim(0, 500)
    plt.ylim(0, 500)
    plt.savefig("viz15_hexbin_pm25_pm10.png")
    plt.close()


if __name__ == "__main__":
    main()
