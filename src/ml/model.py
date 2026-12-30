
import os
import fastf1
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error


YEAR = 2022
TRAINDATA = ["Bahrain", "Saudi Arabia", "Spain", "France"]
TESTDATA = "Netherlands"


fastf1.set_log_level("error")
os.makedirs("cache", exist_ok=True)
os.makedirs("results", exist_ok=True)
fastf1.Cache.configure(cache_dir="cache")


def load_race(gp):

    """Load one race clean laps otherwise dont"""
    try:
        session = fastf1.get_session(YEAR, gp, "R")
        session.load(telemetry=False, messages=False)
        laps = session.laps
    except Exception as error:
        print(f"{gp}: did not load ({type(error).__name__})")
        return None

    if session.weather_data["Rainfall"].any():
        print(f" {gp}: did not load due to rain ")
        return None

    laps = laps.pick_track_status("1") # only "green-flag" laps
    laps = laps.pick_wo_box() # removes in/out-aps
    laps = laps.pick_quicklaps() # remove slow laps (e.g. due to driver mistake)
    laps = laps.dropna(subset=["LapTime", "TyreLife", "Compound"])
    laps = laps[laps["Compound"].isin(["SOFT", "MEDIUM", "HARD"])]


    df = pd.DataFrame({
        "Race": gp,
        "Driver": laps["Driver"],
        "Compound": laps["Compound"],
        "TyreLife": laps["TyreLife"],
        "LapFraction": laps["LapNumber"] / laps["LapNumber"].max(),
        "LapSeconds": laps["LapTime"].dt.total_seconds(),
    })
    
    # target of how much slower or faster than drivers normal pace in x race
    drivermedian = df.groupby("Driver")["LapSeconds"].median()
    driverNormal =df["Driver"].map(drivermedian)
    df["LapDelta"] = df["LapSeconds"] - driverNormal    
    print(f"{gp}: {len(df)} clean laps")
    return df


def features(df):
    X = df[["TyreLife", "LapFraction"]].copy()

    for compound in ["SOFT", "MEDIUM", "HARD"]:
        X["Compound" + compound] = (df["Compound"] ==compound).astype(float)
        
    return X.astype(float)

races = []
for gp in TRAINDATA:
    race = load_race(gp)

    if race is not None:
        races.append(race)

train = pd.concat(races)
test =load_race(TESTDATA)

X_train, y_train = features(train), train["LapDelta"]
X_test = features(test).reindex(columns=X_train.columns, fill_value=0)
y_test =test["LapDelta"]

baseline_error = mean_absolute_error(y_test, [0]*len(y_test))
print(f"Naive guess: average error {baseline_error:.3f}s/lap")

models ={
    "Linear regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=42),
}

predictions = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions[name] = model.predict(X_test)
    error = mean_absolute_error(y_test, predictions[name])
    print(f"{name + ':':29} average error {error:.3f}s/lap")


# plot1: prediction vs actual LapDeltas (test race)
plt.figure(figsize=(6, 6))
plt.scatter(y_test, predictions["Random Forest"], alpha=0.4, s=12)
limits = [y_test.min(), y_test.max()]
plt.plot(limits, limits, color="green", linewidth=1, label="goal")
plt.xlabel("lap delta in s")
plt.ylabel("predicted lap delta in s")
plt.title(f"random forest on test: {TESTDATA} {YEAR}")
plt.legend()
plt.tight_layout()
plt.savefig("results/predicted_vs_actual.png", dpi=150)

# plot2: model on tyre wear (mid-race)
plt.figure(figsize=(7, 4.5))
for compound in ["SOFT", "MEDIUM", "HARD"]:
    ages = list(range(1, 36))
    grid = pd.DataFrame({"TyreLife": ages, "LapFraction": 0.5, "Compound": compound})
    X_grid = features(grid).reindex(columns=X_train.columns, fill_value=0)
    plt.plot(ages, models["Random Forest"].predict(X_grid), label=compound)
plt.xlabel("tyre age")
plt.ylabel("predicted lap delta (s)")
plt.title("models degredation (random forest mid-race)")
plt.legend()
plt.tight_layout()
plt.savefig("results/learned_tyre_wear.png", dpi=150)

plt.show()



