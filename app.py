import base64
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression

TEAMS = ["Barcelona", "Real Madrid"]

st.set_page_config(page_title="Galib's El Clasico Predictor", page_icon="⚽")


def set_background(file):
    path = Path(__file__).parent / file
    if not path.exists():
        return
    data = base64.b64encode(path.read_bytes()).decode()
    st.markdown(f"""<style>
    .stApp {{
        background: linear-gradient(rgba(0,0,0,.7), rgba(0,0,0,.7)),
                    url("data:image/jpeg;base64,{data}") center / cover fixed;
    }}
    .stApp h1, .stApp h3, .stApp p, .stApp label {{ color: white; }}
    .stApp button p, .stApp [data-baseweb="select"] * {{ color: initial; }}
    </style>""", unsafe_allow_html=True)


set_background("background.jpg")


def make_features(df, home, away, is_league, season):
    past = df[(df["season"] < season) & (df["season"] >= season - 3)]  # previous 3 seasons
    if past.empty:
        return None
    home_goals = past["home_goals"].where(past["home"] == home, past["away_goals"])
    away_goals = past["home_goals"].where(past["home"] == away, past["away_goals"])
    return {
        "home_is_barca": int(home == "Barcelona"),
        "home_win_rate": (past["winner"] == home).mean(),
        "away_win_rate": (past["winner"] == away).mean(),
        "draw_rate": (past["winner"] == "Draw").mean(),
        "goal_diff": home_goals.mean() - away_goals.mean(),
        "is_league": is_league,
    }


@st.cache_resource
def train():
    df = pd.read_csv("el_clasico.csv")
    X, y = [], []
    for _, r in df.sort_values("season").iterrows():
        league = int("Primera" in r["competition"] or "La Liga" in r["competition"])
        f = make_features(df, r["home"], r["away"], league, r["season"])
        if f is None:
            continue
        X.append(f)
        y.append("Draw" if r["winner"] == "Draw" else "Home" if r["winner"] == r["home"] else "Away")
    model = LogisticRegression(max_iter=1000).fit(pd.DataFrame(X), y)
    return df, model


df, model = train()

st.title("⚽ Galib's El Clasico Predictor")
home = st.selectbox("Home team", TEAMS)
away = TEAMS[1 - TEAMS.index(home)]
st.write(f"Away team: **{away}**")
competition = st.selectbox("Competition", ["La Liga", "Cup (Copa / Supercopa / UCL)"])

latest = int(df["season"].max())
season = st.selectbox("Season", list(range(latest, 1997, -1)),
                      format_func=lambda y: f"{y}-{(y + 1) % 100:02d}")

if st.button("Predict"):
    f = make_features(df, home, away, int(competition == "La Liga"), season)
    p = dict(zip(model.classes_, model.predict_proba(pd.DataFrame([f]))[0]))
    for label, value in [(f"{home} win", p["Home"]), ("Draw", p["Draw"]), (f"{away} win", p["Away"])]:
        st.write(f"{label}: **{value:.0%}**")
        st.progress(float(value))

    played = df[df["season"] == season]
    if not played.empty:
        st.subheader("Actual results in this season")
        st.dataframe(played[["competition", "home", "home_goals", "away_goals", "away"]], hide_index=True)

st.caption("Student project. Test accuracy 47.4%, same as the baseline. "
           "These are rough estimates, not reliable predictions.")
