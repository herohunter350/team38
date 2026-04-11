"""
prepare_data.py
---------------
Builds a clean two-column CSV (Resume, Category) by combining:

  1. data/data.csv  — 962 rows with 25 clean tech/domain job categories.
     Used as the primary, high-quality training source.

  2. data/resume_data.csv  — matched-resume dataset.
     Each resume appears once per job posting (~28). We pick the single
     BEST-MATCHED job (highest matched_score >= MIN_SCORE) per unique resume,
     then map the 28 granular titles to the same broad categories as data.csv.

Output: data/resume_dataset.csv  (Resume, Category)
"""

import ast
import os
import pandas as pd

DATA_CSV_PATH = os.path.join("data", "data.csv")
RAW_PATH      = os.path.join("data", "resume_data.csv")
OUTPUT_PATH   = os.path.join("data", "resume_dataset.csv")

MIN_SCORE = 0.60

# Map the 28 granular job_position_name labels → broad categories
# that align with the existing data.csv categories where possible
CATEGORY_MAP = {
    # -- Software / Engineering --
    "Senior Software Engineer":                                                                   "Java Developer",
    "Full Stack Developer (Python,React js)":                                                     "Web Designing",
    "Senior iOS Engineer":                                                                        "Java Developer",
    "DevOps Engineer":                                                                            "DevOps Engineer",
    "Executive/ Sr. Executive -IT":                                                               "Operations Manager",

    # -- Network / Systems --
    "Network Support Engineer":                                                                   "Network Security Engineer",
    "System Administrator (Operation & Maintenance of Server, Storage & Service Desk System)":   "Operations Manager",

    # -- Database --
    "Database Administrator (DBA)":                                                              "Database",

    # -- AI / Data / ML --
    "AI Engineer":                                                                                "Data Science",
    "Machine Learning (ML) Engineer":                                                             "Data Science",
    "Intern (Generative AI Engineering - 2D/3D Image Generation)":                               "Data Science",
    "Data Engineer":                                                                              "Hadoop",
    "Data Science Engineer":                                                                      "Data Science",

    # -- Civil / Mechanical --
    "Civil Engineer":                                                                             "Civil Engineer",
    "Site Engineer":                                                                              "Civil Engineer",
    "Project Coordinator (Civil)":                                                                "Civil Engineer",
    "Mechanical Engineer":                                                                        "Mechanical Engineer",
    "Mechanical Designer":                                                                        "Mechanical Engineer",
    "Management Trainee - Mechanical":                                                            "Mechanical Engineer",

    # -- HR / Admin --
    "HR Officer":                                                                                 "HR",
    "Manager- Human Resource Management (HRM)":                                                   "HR",
    "Asst. Manager/ Manger (Administrative)":                                                    "HR",

    # -- Finance / Accounting / Audit --
    "Executive - VAT":                                                                            "Business Analyst",
    "Sr.Officer / Executive - Internal Audit":                                                    "Business Analyst",
    "Head of Internal Control & Compliance (ICC) - SEVP/DMD":                                    "Business Analyst",

    # -- Business / Marketing --
    "Business Development Executive":                                                             "Sales",
    "Marketing Officer":                                                                          "Sales",
    "Executive/ Senior Executive- Trade Marketing, Hygiene Products":                             "Sales",
}


def safe_parse_list(val) -> str:
    if pd.isna(val) or str(val).strip() in ("", "None", "N/A"):
        return ""
    try:
        parsed = ast.literal_eval(str(val))
        if isinstance(parsed, list):
            flat = []
            for item in parsed:
                if isinstance(item, list):
                    flat.extend(item)
                else:
                    flat.append(item)
            return " ".join(str(x) for x in flat if x and str(x) not in ("None", "N/A"))
    except Exception:
        pass
    return str(val).strip()


def build_resume_text(row) -> str:
    parts = []
    skills = safe_parse_list(row.get("skills", ""))
    if skills:
        parts.append(skills)
    objective = str(row.get("career_objective", "")).strip()
    if objective and objective not in ("nan", "None", "N/A"):
        parts.append(objective)
    positions = safe_parse_list(row.get("role_positions", ""))
    if positions:
        parts.append(positions)
    related = safe_parse_list(row.get("related_skils_in_job", ""))
    if related:
        parts.append(related)
    return " ".join(parts)


def load_data_csv() -> pd.DataFrame:
    """Load the primary clean dataset (data.csv)."""
    if not os.path.exists(DATA_CSV_PATH):
        print(f"[WARN] {DATA_CSV_PATH} not found — skipping.")
        return pd.DataFrame(columns=["Resume", "Category"])
    df = pd.read_csv(DATA_CSV_PATH)
    df = df.rename(columns={"Resume": "Resume", "Category": "Category"})
    df = df[["Category", "Resume"]].rename(columns={"Category": "Category", "Resume": "Resume"})
    df = df.dropna(subset=["Resume", "Category"])
    df["Resume"]   = df["Resume"].astype(str).str.strip()
    df["Category"] = df["Category"].astype(str).str.strip()
    df = df[df["Resume"] != ""]
    print(f"Loaded {DATA_CSV_PATH}: {len(df)} rows, {df['Category'].nunique()} categories")
    return df[["Resume", "Category"]]


def load_resume_data() -> pd.DataFrame:
    """Load resume_data.csv and select best-match job per unique resume."""
    if not os.path.exists(RAW_PATH):
        print(f"[WARN] {RAW_PATH} not found — skipping.")
        return pd.DataFrame(columns=["Resume", "Category"])

    df = pd.read_csv(RAW_PATH, low_memory=False)

    label_col = None
    for col in df.columns:
        if col.strip().lstrip("\ufeff") == "job_position_name":
            label_col = col
            break
    if label_col is None:
        print("[WARN] job_position_name column not found in resume_data.csv.")
        return pd.DataFrame(columns=["Resume", "Category"])

    df["Resume"]        = df.apply(build_resume_text, axis=1)
    df["matched_score"] = pd.to_numeric(df["matched_score"], errors="coerce").fillna(0.0)
    df["RawLabel"]      = df[label_col].astype(str).str.strip().str.replace("\n", " ")

    # Filter by confidence and deduplicate
    df = df[df["matched_score"] >= MIN_SCORE]
    df = df.sort_values("matched_score", ascending=False)
    df = df.drop_duplicates(subset="Resume", keep="first")

    # Map to broad categories
    df["Category"] = df["RawLabel"].map(CATEGORY_MAP)
    df = df[df["Category"].notna()]
    df = df[df["Resume"].str.strip() != ""]

    result = df[["Resume", "Category"]].reset_index(drop=True)
    print(f"Loaded {RAW_PATH}: {len(result)} rows, {result['Category'].nunique()} categories")
    return result


def main():
    from_data   = load_data_csv()
    from_resume = load_resume_data()

    # Clean each source individually
    for src in [from_data, from_resume]:
        src["Resume"]   = src["Resume"].astype(str).str.strip()
        src["Category"] = src["Category"].astype(str).str.strip()

    # Remove aug rows whose Resume text already exists in primary data.csv
    primary_texts = set(from_data["Resume"].tolist())
    from_resume_deduped = from_resume[
        ~from_resume["Resume"].isin(primary_texts)
    ].drop_duplicates(subset="Resume")

    combined = pd.concat([from_data, from_resume_deduped], ignore_index=True)
    combined = combined[combined["Resume"] != ""]
    combined = combined[~combined["Category"].isin(["nan", "None", "N/A", ""])]
    combined = combined.reset_index(drop=True)

    print(f"\n{'='*60}")
    print(f"Combined dataset: {len(combined)} rows, {combined['Category'].nunique()} categories")
    print("\nCategory distribution:")
    print(combined["Category"].value_counts().to_string())

    combined[["Resume", "Category"]].to_csv(OUTPUT_PATH, index=False)
    print(f"\n✅ Saved {len(combined)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
