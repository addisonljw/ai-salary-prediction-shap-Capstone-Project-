"""Shared helpers for the CP2 notebooks.

AI Job Market Analysis and Salary Prediction with Explainable Machine Learning
Addison Loo Jie Wen (22081293), Capstone Project 2.

Everything that more than one notebook needs lives here: paths, the fixed
random seed, category orders, the GDP-per-capita join, the grouped features
of Table 3.4 in the report and the scikit-learn preprocessing pipeline.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42

import os

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
# CP2_QUICK=1 runs every notebook on a small sample with small models as a smoke test;
# its outputs go to a separate folder so that they can never be mistaken for results.
QUICK = os.environ.get("CP2_QUICK", "0") == "1"
OUT = ROOT / ("outputs_quick" if QUICK else "outputs_final")
CLEAN = OUT / "clean.pkl"
FIG = OUT / "figures"
TAB = OUT / "tables"
MODELS = OUT / "models"
for _p in (FIG, TAB, MODELS):
    _p.mkdir(parents=True, exist_ok=True)

DATASET = DATA / "Global_AI_Salary_-_CP2_Dataset.csv"

# --------------------------------------------------------------------------
# Category orders (Tables 3.2 and 3.4 of the report)
# --------------------------------------------------------------------------
EXPERIENCE_ORDER = ["Entry (0-1 yrs)", "Mid (2-4 yrs)", "Senior (5-7 yrs)", "Executive (8+ yrs)"]
EXPERIENCE_BRACKETS = {"Entry (0-1 yrs)": (0, 1), "Mid (2-4 yrs)": (2, 4),
                       "Senior (5-7 yrs)": (5, 7), "Executive (8+ yrs)": (8, 99)}
SIZE_ORDER = ["Micro (2-9)", "Small (10-99)", "Medium (100-499)", "Large (500-4,999)", "Enterprise (5,000+)"]
EDUCATION_ORDER = ["High School", "Diploma", "Bachelor's", "Master's", "PhD/Professional"]
TIER_ORDER = ["Entry (<$100k)", "Mid ($100-150k)", "Upper-Mid ($150-200k)", "Senior ($200-300k)", "Elite (>$300k)"]
SEA_COUNTRIES = ["Indonesia", "Malaysia", "Philippines", "Singapore", "Thailand", "Vietnam"]

# Grouping thresholds (Table 3.4)
MIN_COUNTRY, MIN_TITLE, MIN_CITY = 300, 100, 100

NUMERIC = ["log_gdp_per_capita", "work_year", "years_of_experience"]
ORDINAL = ["experience_level", "company_size"]
NOMINAL = ["country_group", "job_category", "title_group", "education_required",
           "industry", "remote_work", "city_group"]
SKILLS = "required_skills"
FEATURES = NUMERIC + ORDINAL + NOMINAL + [SKILLS]
TARGET = "annual_salary_usd"

# --------------------------------------------------------------------------
# Plot style: one blue for magnitude, fixed categorical order, quiet axes
# --------------------------------------------------------------------------
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"
CAT = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN]
GREY = "#8a8985"


def set_style():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
        "xtick.color": "#52514e", "ytick.color": "#52514e",
        "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
    })


def savefig(fig, name):
    path = FIG / f"{name}.png"
    fig.savefig(path)
    return path


def usd(x, _pos=None):
    return f"${x/1000:,.0f}k"


# --------------------------------------------------------------------------
# Reference values embedded from external sources, so that the package
# runs from the project dataset alone
# --------------------------------------------------------------------------
# GDP per capita (current USD) for each dataset country: World Bank GDP and
# population series (as redistributed at github.com/datasets), most recent
# year available for both series, GDP divided by population [8].
# country: (ISO3 code, year, GDP per capita)
GDP_PER_CAPITA = {
    'Algeria': ('DZA', 2023, 5196.654385677843),
    'American Samoa': ('ASM', 2022, 18017.458938397252),
    'Argentina': ('ARG', 2023, 14067.059813186752),
    'Armenia': ('ARM', 2023, 8167.90966874608),
    'Australia': ('AUS', 2023, 64659.874673853374),
    'Austria': ('AUT', 2023, 56509.8171224532),
    'Bangladesh': ('BGD', 2023, 2551.0177267414233),
    'Belgium': ('BEL', 2023, 53668.88583997832),
    'Bosnia and Herzegovina': ('BIH', 2023, 8494.276069303656),
    'Brazil': ('BRA', 2023, 10294.866680777983),
    'Bulgaria': ('BGR', 2023, 15757.833230558557),
    'Canada': ('CAN', 2023, 53436.56184608877),
    'Chile': ('CHL', 2023, 17067.813615060055),
    'China': ('CHN', 2023, 12614.060994892257),
    'Colombia': ('COL', 2023, 6948.244492683732),
    'Costa Rica': ('CRI', 2023, 16942.026811937547),
    'Croatia': ('HRV', 2023, 21423.722737391745),
    'Cyprus': ('CYP', 2023, 23962.972327532323),
    'Czech Republic': ('CZE', 2023, 30454.44226667074),
    'DR Congo': ('COD', 2023, 627.5021816909327),
    'Denmark': ('DNK', 2023, 67967.38186855623),
    'Dominican Republic': ('DOM', 2023, 10717.627671220362),
    'Ecuador': ('ECU', 2023, 6609.804081549568),
    'Egypt': ('EGY', 2023, 3456.7896845625296),
    'El Salvador': ('SLV', 2023, 5391.069261813383),
    'Estonia': ('EST', 2023, 29734.558207522852),
    'Finland': ('FIN', 2023, 53759.31004202677),
    'France': ('FRA', 2023, 44329.424492372484),
    'Germany': ('DEU', 2023, 53502.54434078975),
    'Greece': ('GRC', 2023, 22888.275088687573),
    'Guatemala': ('GTM', 2023, 5630.421296104073),
    'Honduras': ('HND', 2023, 3231.657244619361),
    'Hong Kong': ('HKG', 2023, 50696.59031840462),
    'Hungary': ('HUN', 2023, 22141.866979927618),
    'India': ('IND', 2023, 2468.5306807484526),
    'Indonesia': ('IDN', 2023, 4876.314327031882),
    'Iran': ('IRN', 2023, 4431.191306137038),
    'Ireland': ('IRL', 2023, 102725.32181897882),
    'Israel': ('ISR', 2023, 51771.90534085727),
    'Italy': ('ITA', 2023, 38228.04413865236),
    'Jamaica': ('JAM', 2023, 6839.7250240818075),
    'Japan': ('JPN', 2023, 33834.39210564533),
    'Jordan': ('JOR', 2023, 4442.057539157164),
    'Kazakhstan': ('KAZ', 2023, 12858.818680198197),
    'Kenya': ('KEN', 2023, 1941.498220306707),
    'Latvia': ('LVA', 2023, 23160.188394862824),
    'Lebanon': ('LBN', 2022, 3654.358455348785),
    'Lesotho': ('LSO', 2023, 885.1671248704462),
    'Lithuania': ('LTU', 2023, 27105.726267121452),
    'Luxembourg': ('LUX', 2023, 128678.1899428261),
    'Malaysia': ('MYS', 2023, 11377.482151592072),
    'Mali': ('MLI', 2023, 879.4979426989534),
    'Malta': ('MLT', 2023, 37914.27081907575),
    'Mexico': ('MEX', 2023, 13788.269955448377),
    'Netherlands': ('NLD', 2023, 62545.026129565194),
    'New Zealand': ('NZL', 2023, 48743.40446772038),
    'Nigeria': ('NGA', 2023, 1592.1110361991891),
    'North Macedonia': ('MKD', 2023, 8075.887858627837),
    'Norway': ('NOR', 2023, 87961.66905970746),
    'Pakistan': ('PAK', 2023, 1367.1204448948524),
    'Panama': ('PAN', 2023, 18700.80890220799),
    'Peru': ('PER', 2023, 7906.585028579999),
    'Philippines': ('PHL', 2023, 3804.8725797521042),
    'Poland': ('POL', 2023, 22111.9550567621),
    'Portugal': ('PRT', 2023, 27138.90068120426),
    'Puerto Rico': ('PRI', 2023, 36800.83675791889),
    'Romania': ('ROU', 2023, 18414.63920686424),
    'Russia': ('RUS', 2023, 14054.619115701833),
    'Saudi Arabia': ('SAU', 2023, 31676.451778739633),
    'Serbia': ('SRB', 2023, 11352.113542195279),
    'Singapore': ('SGP', 2023, 84734.25592060536),
    'Slovakia': ('SVK', 2023, 24470.238537882957),
    'Slovenia': ('SVN', 2023, 32170.731463829223),
    'South Africa': ('ZAF', 2023, 5976.38590858831),
    'South Korea': ('KOR', 2023, 33121.37128855084),
    'Spain': ('ESP', 2023, 32691.04590592893),
    'Sweden': ('SWE', 2023, 56305.25020076702),
    'Switzerland': ('CHE', 2023, 99556.54441391771),
    'Thailand': ('THA', 2023, 7181.694650029355),
    'Türkiye': ('TUR', 2023, 12985.758476443963),
    'UAE': ('ARE', 2023, 48090.941050339105),
    'UK': ('GBR', 2023, 48741.096527858565),
    'USA': ('USA', 2023, 81248.77366353512),
    'Ukraine': ('UKR', 2023, 4737.439332331367),
    'Venezuela': ('VEN', 2014, 15943.612719716344),
    'Vietnam': ('VNM', 2023, 4282.088517305061),
    'Zambia': ('ZMB', 2023, 1358.9402874367188),
}

# Stack Overflow 2024 Developer Survey [28]: Malaysian respondents reporting a
# yearly compensation (converted to USD by the survey). Used in Notebook 4.
SO2024_MALAYSIA = {"n": 54, "median": 18116.0, "q25": 10594.0, "q75": 27969.0}

# Calibrated deviation of each country's senior experience effect from the
# pooled effect (log scale), set when the dataset was prepared (Section 3.2 of
# the report). Used for the country-level check in Notebook 3.
CALIBRATED_SENIOR_DEVIATION = {
    'Algeria': -0.0682849981144697,
    'American Samoa': 0.0,
    'Argentina': 0.166258242383037,
    'Armenia': 0.0279188796668987,
    'Australia': -0.0483592772192509,
    'Austria': -0.0085084177966932,
    'Bangladesh': 0.1668482817741877,
    'Belgium': -0.0226189049456733,
    'Bosnia and Herzegovina': -0.0582730619264609,
    'Brazil': 0.1853739918907559,
    'Bulgaria': 0.0360297257507049,
    'Canada': -0.0874827693589041,
    'Chile': 0.0929928369293333,
    'China': 0.0336004245800178,
    'Colombia': 0.1040143388376683,
    'Costa Rica': 0.1117470886389331,
    'Croatia': -0.0424449504451834,
    'Cyprus': 0.034064933916427,
    'Czech Republic': 0.0854817602847331,
    'DR Congo': -0.0372998862459533,
    'Denmark': -0.0026010341882102,
    'Dominican Republic': 0.1060890082015187,
    'Ecuador': 0.1067647343684074,
    'Egypt': -0.1213026299249734,
    'El Salvador': 0.1117470886389331,
    'Estonia': -0.0072219722573285,
    'Finland': -0.0867959279274394,
    'France': -0.070891961566367,
    'Germany': -0.0017589745226204,
    'Greece': -0.0484621089712486,
    'Guatemala': 0.1117470886389331,
    'Honduras': 0.1117470886389331,
    'Hong Kong': -0.0087152012147623,
    'Hungary': 0.012573601180142,
    'India': 0.2290606666718879,
    'Indonesia': 0.1007600791516325,
    'Iran': 0.1742287054712229,
    'Ireland': -0.0507099801203981,
    'Israel': 0.0820669640586489,
    'Italy': -0.0810639013004959,
    'Jamaica': 0.1117470886389331,
    'Japan': -0.0104768920185044,
    'Jordan': 0.0279188796668987,
    'Kazakhstan': 0.0,
    'Kenya': 0.0085671772140671,
    'Latvia': -0.0289046759744907,
    'Lebanon': 0.0279188796668987,
    'Lesotho': -0.0372998862459533,
    'Lithuania': 0.0583852510590471,
    'Luxembourg': -0.0524619476981616,
    'Malaysia': 0.2351313958863597,
    'Mali': -0.0372998862459533,
    'Malta': -0.0582730619264609,
    'Mexico': 0.1253124718361833,
    'Netherlands': -0.1997554818927071,
    'New Zealand': -0.0846696310906338,
    'Nigeria': -0.0976520749964811,
    'North Macedonia': -0.0582730619264609,
    'Norway': -0.0866147881655421,
    'Pakistan': 0.2173005014523684,
    'Panama': 0.1117470886389331,
    'Peru': 0.1037898656089161,
    'Philippines': 0.1257945362856178,
    'Poland': 0.2292119975903896,
    'Portugal': -0.0751925904403912,
    'Puerto Rico': 0.1117470886389331,
    'Romania': 0.14655787399856,
    'Russia': -0.0430270709931742,
    'Saudi Arabia': 0.0279188796668987,
    'Serbia': 0.0221980934455874,
    'Singapore': 0.0641256798640401,
    'Slovakia': 0.060682518093212,
    'Slovenia': -0.057709405710356,
    'South Africa': 0.0249890913613659,
    'South Korea': 0.0035002520027804,
    'Spain': -0.0622395082230639,
    'Sweden': -0.0936651381468263,
    'Switzerland': -0.1047856476108664,
    'Thailand': 0.0818957717788872,
    'Türkiye': -0.1013146697919269,
    'UAE': 0.0784989997025881,
    'UK': -0.0214632121211195,
    'USA': -0.138953496144308,
    'Ukraine': 0.0884985982175311,
    'Venezuela': 0.1054217817348425,
    'Vietnam': 0.0248579169797341,
    'Zambia': -0.0372998862459533,
}


# --------------------------------------------------------------------------
# Data loading and feature construction
# --------------------------------------------------------------------------
def load_raw(path=None):
    return pd.read_csv(DATASET if path is None else path)


def gdp_per_capita_table(countries):
    """GDP per capita (current USD) for each dataset country, from the embedded
    World Bank values in GDP_PER_CAPITA (most recent year available)."""
    rows = []
    for c in countries:
        if c in GDP_PER_CAPITA:
            code, year, value = GDP_PER_CAPITA[c]
            rows.append((c, code, year, value))
        else:
            rows.append((c, None, np.nan, np.nan))
    return pd.DataFrame(rows, columns=["country", "iso3", "gdp_year", "gdp_per_capita"])


def add_features(df):
    """Add the grouped and joined features of Table 3.4. The grouping uses
    record counts only (never the salary), so it cannot leak the target."""
    df = df.copy()
    vc = df["country"].value_counts()
    df["country_group"] = np.where(df["country"].map(vc) >= MIN_COUNTRY, df["country"], "Other")
    vt = df["job_title"].value_counts()
    df["title_group"] = np.where(df["job_title"].map(vt) >= MIN_TITLE, df["job_title"], "Other title")
    vci = df["city"].value_counts()
    df["city_group"] = np.where(df["city"].map(vci) >= MIN_CITY, df["city"], "Other city")
    g = gdp_per_capita_table(sorted(df["country"].unique())).set_index("country")
    df["gdp_per_capita"] = df["country"].map(g["gdp_per_capita"])
    df["log_gdp_per_capita"] = np.log(df["gdp_per_capita"])
    df["log_salary"] = np.log(df[TARGET])
    df["is_sea"] = df["country"].isin(SEA_COUNTRIES)
    return df


def encode_ordinals(X):
    """Label-encode the two ordinal features in their natural order."""
    X = X.copy()
    X["experience_level"] = X["experience_level"].map({k: i for i, k in enumerate(EXPERIENCE_ORDER)}).astype(float)
    X["company_size"] = X["company_size"].map({k: i for i, k in enumerate(SIZE_ORDER)}).astype(float)
    return X


def split_skills(s):
    return s.split("|")


def make_preprocessor(numeric=NUMERIC, ordinal=ORDINAL, nominal=NOMINAL, skills=True):
    """ColumnTransformer of Table 3.4. Fitted on training data only."""
    steps = [
        ("num", StandardScaler(), list(numeric)),
        ("ord", "passthrough", list(ordinal)),
        ("nom", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5, sparse_output=True),
         list(nominal)),
    ]
    if skills:
        steps.append(("skill", CountVectorizer(tokenizer=split_skills, token_pattern=None,
                                               lowercase=False, binary=True), SKILLS))
    return ColumnTransformer(steps, sparse_threshold=1.0, verbose_feature_names_out=True)


def feature_groups(pre):
    """Map every encoded column back to the original feature it came from."""
    names = pre.get_feature_names_out()
    groups = []
    for n in names:
        block, rest = n.split("__", 1)
        if block in ("num", "ord"):
            groups.append(rest)
        elif block == "skill":
            groups.append(SKILLS)
        else:
            groups.append(next(f for f in sorted(NOMINAL, key=len, reverse=True) if rest.startswith(f + "_")))
    return np.array(names), np.array(groups)


def make_strata(df, min_size=10):
    """Stratification label: country group x experience level. Strata with fewer
    than min_size records (almost all of them Executive cells of small countries)
    are pooled with the Senior stratum of the same country group."""
    lvl = df["experience_level"].replace({"Executive (8+ yrs)": "Senior (5-7 yrs)"})
    strat = df["country_group"] + "|" + df["experience_level"]
    vc = strat.value_counts()
    return strat.where(strat.map(vc) >= min_size, df["country_group"] + "|" + lvl)


def to_dense(M):
    return M.toarray() if hasattr(M, "toarray") else M


def subgroup_masks(df):
    """The six subgroups compared in the SHAP analysis."""
    return {
        "International": np.ones(len(df), dtype=bool),
        "United States": (df["country"] == "USA").values,
        "China": (df["country"] == "China").values,
        "Rest of world": (~df["country"].isin(["USA", "China"])).values,
        "South-eastern Asia": df["country"].isin(SEA_COUNTRIES).values,
        "Malaysia": (df["country"] == "Malaysia").values,
    }


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def smearing_factor(log_residuals):
    """Duan's (1983) smearing estimate: mean of the exponentiated residuals."""
    return float(np.mean(np.exp(log_residuals)))


def usd_metrics(y_usd, pred_usd):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    mse = mean_squared_error(y_usd, pred_usd)
    return {
        "RMSE": float(np.sqrt(mse)), "MAE": float(mean_absolute_error(y_usd, pred_usd)), "MSE": float(mse),
        "R2": float(r2_score(y_usd, pred_usd)),
        "MAPE": float(np.mean(np.abs(pred_usd - y_usd) / y_usd) * 100),
    }


# --------------------------------------------------------------------------
# Cleaning routine for raw files that contain real-world style errors
# (a no-op on an already clean file)
# --------------------------------------------------------------------------
CAT_COLS = ["job_title", "job_category", "experience_level", "education_required", "industry",
            "company_size", "remote_work", "city", "country", "UN_region"]
SYNONYMS = {
    "remote_work": {"onsite": "On-site", "on site": "On-site", "in-person": "On-site", "in person": "On-site",
                    "fully remote": "Remote", "wfh": "Remote", "hybrid work": "Hybrid"},
    "education_required": {"bachelors": "Bachelor's", "bachelor": "Bachelor's", "bsc": "Bachelor's",
                           "masters": "Master's", "master": "Master's", "msc": "Master's",
                           "phd": "PhD/Professional", "doctorate": "PhD/Professional",
                           "highschool": "High School", "high-school": "High School"},
    "country": {"united states": "USA", "united states of america": "USA", "us": "USA", "u.s.": "USA",
                "u.s.a.": "USA", "united kingdom": "UK", "great britain": "UK", "u.k.": "UK",
                "republic of korea": "South Korea", "korea": "South Korea", "turkey": "Türkiye",
                "viet nam": "Vietnam", "russian federation": "Russia"},
}


def _key(s):
    return " ".join(str(s).replace(",", "").split()).lower()


def _best_spelling(x, fix_case=True):
    """Canonical spelling: prefer spellings without stray spaces and in mixed case (all-upper and
    all-lower variants are typical entry errors), then the most frequent among those."""
    vc = x.value_counts()
    def bad_case(v):
        letters = [ch for ch in v if ch.isalpha()]
        return len(letters) > 3 and (v.isupper() or v.islower())
    if not fix_case:                                       # e.g. skills, where HTML and pandas are correct
        return sorted(vc.index, key=lambda v: (v != v.strip(), -vc[v]))[0].strip()
    best = sorted(vc.index, key=lambda v: (v != v.strip(), bad_case(v), -vc[v]))[0].strip()
    return best.title() if bad_case(best) else best          # no correctly cased spelling exists


def clean_raw(df, reference=None):
    """Clean a raw salary file. Returns (clean dataframe, log of what was done).

    reference: optional clean dataframe whose spellings define the canonical
    labels; by default the most frequent spelling of each normalised label is used.
    """
    df = df.copy()
    log = {"rows in": len(df)}
    ref = df if reference is None else reference
    # 1. label variants: whitespace, case, punctuation and known synonyms
    changed = 0
    for c in CAT_COLS:
        s = ref[c].dropna().astype(str)
        canon = (pd.DataFrame({"k": s.map(_key), "v": s}).groupby("k")["v"]
                 .agg(_best_spelling).to_dict())
        canon.update({k: v for k, v in SYNONYMS.get(c, {}).items()})
        before = df[c].copy()
        df[c] = df[c].map(lambda v: canon.get(_key(v), str(v).strip()) if pd.notna(v) else np.nan)
        changed += int(((before != df[c]) & before.notna()).sum())
    log["labels standardised"] = changed
    # 2. skills: whitespace, case, duplicates inside a list
    toks = ref["required_skills"].dropna().astype(str).str.split("|").explode().str.strip()
    toks = toks[toks != ""]
    vocab = (pd.DataFrame({"k": toks.str.lower(), "v": toks}).groupby("k")["v"]
             .agg(lambda x: _best_spelling(x, fix_case=False)).to_dict())     # most frequent spelling wins
    def fix_skills(v):
        if pd.isna(v) or not str(v).strip():
            return np.nan
        out = []
        for t in str(v).split("|"):
            t = vocab.get(t.strip().lower(), t.strip())
            if t and t not in out:
                out.append(t)
        return "|".join(out)
    before = df["required_skills"].copy()
    df["required_skills"] = df["required_skills"].map(fix_skills)
    log["skill lists standardised"] = int(((before != df["required_skills"]) & before.notna()).sum())
    # 3. location: recover country from city where the city name is unique, then region from country
    city_country = ref.dropna(subset=["city", "country"]).groupby("city")["country"].agg(lambda x: x.mode().iloc[0] if x.nunique() == 1 else np.nan)
    miss = df["country"].isna() & df["city"].notna()
    df.loc[miss, "country"] = df.loc[miss, "city"].map(city_country)
    log["country recovered from city"] = int((miss & df["country"].notna()).sum())
    region = ref.dropna(subset=["country", "UN_region"]).groupby("country")["UN_region"].first()
    miss = df["UN_region"].isna() & df["country"].notna()
    df.loc[miss, "UN_region"] = df.loc[miss, "country"].map(region)
    log["region recovered from country"] = int(miss.sum())
    # 4. numeric columns
    for c in ["annual_salary_usd", "work_year", "years_of_experience"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    drop = pd.Series(False, index=df.index)
    reasons = {
        "salary missing": df["annual_salary_usd"].isna(),
        "salary not plausible (<= 0 or > 2,000,000)": (df["annual_salary_usd"] <= 0) | (df["annual_salary_usd"] > 2_000_000),
        "work year missing or not 2024/2025": ~df["work_year"].isin([2024, 2025]),
        "years of experience missing or outside 0-60": ~df["years_of_experience"].between(0, 60),
        "country unrecoverable": df["country"].isna(),
        "skills missing": df["required_skills"].isna(),
    }
    ok = df["annual_salary_usd"] > 0
    cmed = df[ok].groupby("country")["annual_salary_usd"].median()
    rel = df["annual_salary_usd"] / df["country"].map(cmed)
    reasons["salary implausible for its country (> 20x or < 1/20 of the country median)"] = (rel > 20) | (rel < 1 / 20)
    lo = df["experience_level"].map(lambda k: EXPERIENCE_BRACKETS.get(k, (np.nan,))[0])
    hi = df["experience_level"].map(lambda k: EXPERIENCE_BRACKETS.get(k, (np.nan, np.nan))[1])
    reasons["years contradict experience level"] = (df["years_of_experience"] < lo) | (df["years_of_experience"] > hi) | lo.isna()
    for k, m in reasons.items():
        m = m.fillna(False) & ~drop
        log[f"dropped: {k}"] = int(m.sum())
        drop |= m
    df = df[~drop].copy()
    # 5. duplicates (after standardisation, so that disguised copies are caught)
    n = len(df)
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset="record_id", keep="first")
    log["dropped: duplicates"] = n - len(df)
    # 6. impute remaining missing categorical values with the most common value in the same country
    for c in ["industry", "company_size", "remote_work", "education_required"]:
        m = df[c].isna()
        if m.any():
            mode = df.groupby("country")[c].agg(lambda x: x.mode().iloc[0] if x.notna().any() else np.nan)
            df.loc[m, c] = df.loc[m, "country"].map(mode)
        log[f"imputed: {c}"] = int(m.sum())
    for c in ["annual_salary_usd", "work_year", "years_of_experience"]:
        df[c] = df[c].astype(int)
    df["salary_tier"] = pd.cut(df["annual_salary_usd"], [0, 100_000, 150_000, 200_000, 300_000, np.inf],
                               labels=TIER_ORDER, right=False).astype(str)
    log["rows out"] = len(df)
    log["share removed %"] = round((1 - len(df) / log["rows in"]) * 100, 2)
    return df.reset_index(drop=True), log
