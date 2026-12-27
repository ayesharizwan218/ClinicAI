"""Creates FICTIONAL appointment data with deliberate quality problems."""
import numpy as np, pandas as pd
r, n = np.random.default_rng(42), 1500
days, prev = r.integers(0, 60, n), r.poisson(0.6, n)
sms, dist = r.choice(["Yes", "No"], n), r.gamma(2, 4, n).round(1)
p = 1 / (1 + np.exp(-(-2.4 + 0.035 * days + 0.6 * prev + 0.03 * dist - 0.6 * (sms == "Yes"))))
y = r.random(n) < p
df = pd.DataFrame({"appointment_id": range(1, n + 1), "age": r.integers(1, 90, n).astype(float),
    "gender": r.choice(["Female", "Male", " female", "M"], n, p=[.5, .42, .04, .04]),
    "department": r.choice(["General", "Cardiology", "Dental", "pediatrics "], n),
    "appointment_day": r.choice(["Mon", "Tue", "Wed", "Thu", "Fri"], n),
    "time_slot": r.choice(["Morning", "Afternoon", "Evening"], n),
    "days_until_appointment": days, "distance_km": dist,
    "previous_appointments": prev + r.poisson(2, n), "previous_no_shows": prev, "sms_reminder": sms,
    "check_in_time": np.where(y, "", "09:00"), "no_show": np.where(y, "Yes", "No")})
df.loc[r.choice(n, 60, False), "age"] = np.nan
df.loc[r.choice(n, 10, False), "age"] = 250
df.loc[r.choice(n, 50, False), "distance_km"] = np.nan
pd.concat([df, df.sample(30, random_state=1)]).to_csv("data/sample_clinical_data.csv", index=False)
