
import pandas as pd
import matplotlib.pyplot as plt

# 1. CSV 데이터 불러오기
df = pd.read_csv("data/SeoulBikeData.csv")

# 2. 데이터 기본 정보 확인
print("===== 데이터 기본 정보 =====")
print("데이터 크기:", df.shape)
print("열 이름:", df.columns.tolist())

# 3. 데이터 유형 및 정보 확인
print("\n===== 데이터 구조 =====")
df.info()

# 4. 비어 있는 데이터 확인
print("\n===== 결측값 확인 =====")
print(df.isnull().sum())

# 5. 대여량의 통계 확인
print("\n===== 대여량 통계 =====")
print(df["Rented Bike Count"].describe())

# 6. 시간대별 평균 대여량 확인
print("\n===== 시간대별 평균 대여량 =====")
print(df.groupby("Hour")["Rented Bike Count"].mean().round(1))

# 7. 계절별 평균 대여량 확인
print("\n===== 계절별 평균 대여량 =====")
print(df.groupby("Seasons")["Rented Bike Count"].mean().round(1))



# 시간대별 평균 대여량 그래프
hourly_data = df.groupby("Hour")["Rented Bike Count"].mean()

plt.figure(figsize=(10, 5))
plt.plot(hourly_data.index, hourly_data.values, marker="o")

plt.title("Average Bike Rentals by Hour")
plt.xlabel("Hour")
plt.ylabel("Average Rentals")
plt.xticks(range(24))
plt.grid(True)

plt.savefig("data/hourly_rentals.png")
plt.show()


# 계절별 평균 대여량 그래프
season_data = df.groupby("Seasons")["Rented Bike Count"].mean()

plt.figure(figsize=(8, 5))
plt.bar(season_data.index, season_data.values)

plt.title("Average Bike Rentals by Season")
plt.xlabel("Season")
plt.ylabel("Average Rentals")
plt.grid(axis="y")

plt.savefig("data/season_rentals.png")
plt.show()

