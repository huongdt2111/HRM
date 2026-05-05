from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"

PERF_DATASET = DATA_DIR / "performance_dataset_vip.csv"
RISK_DATASET = DATA_DIR / "risk_dataset_vip.csv"
ASSIGNMENT_DATASET = DATA_DIR / "assignment_dataset_vip.csv"
CLUSTER_DATASET = DATA_DIR / "employee_clusters_vip.csv"

LEVEL_TO_NUM = {
    "Intern": 0,
    "Fresher": 1,
    "Junior": 2,
    "Middle": 3,
    "Senior": 4,
    "Lead": 5,
    "Manager": 6,
}

PERFORMANCE_LABEL_MAP = {
    "excellent": "Excellent",
    "good": "Good",
    "risk": "Risk",
}

COMPLEXITY_TO_NUM = {"Low": 1, "Medium": 2, "High": 3, "Thấp": 1, "Trung bình": 2, "Cao": 3}
PRIORITY_TO_NUM = {"Low": 1, "Medium": 2, "High": 3, "Thấp": 1, "Trung bình": 2, "Cao": 3}
SKILL_ALIAS = {
    "frontend": ["react", "vue", "frontend", "html", "css", "javascript", "typescript", "reactjs"],
    "backend": ["backend", "api", "java", "spring", "node", "nodejs", "python", "django", "laravel", "rest"],
    "fullstack": ["fullstack", "react", "node", "api", "typescript", "javascript", "sql"],
    "design": ["design", "figma", "ui", "ux"],
    "data": ["data", "sql", "python", "machine learning", "analytics", "power bi"],
}

SPECIALTY_KEYWORDS = {
    "developer": ["lập trình", "developer", "engineering", "backend", "frontend", "fullstack", "mobile", "game dev", "tech lead"],
    "qa": ["kiểm thử", "tester", "qa", "testng", "selenium", "jmeter", "postman"],
    "ba": ["phân tích nghiệp vụ", "business analyst", "system analyst", "bpmn", "uml", "requirements"],
    "pm": ["quản lý dự án", "project manager", "program manager", "pmo", "scrum", "sprint"],
    "design": ["thiết kế", "designer", "ui/ux", "artist", "figma", "wireframing", "photoshop", "illustrator"],
    "support": ["khối hỗ trợ", "recruitment", "hr", "kế toán", "tài chính", "misa"],
    "sales": ["kinh doanh", "crm", "proposal", "negotiation", "khách hàng"],
}


class TaskRecommendationRequest(BaseModel):
    title: str = Field(..., min_length=1)
    project: str | None = None
    complexity: str = "Medium"
    required_skill: str = "fullstack"
    min_level: str = "Junior"
    deadline_days: int = 7
    estimated_hours: int = 40
    priority: str = "Medium"
    department: str | None = None
    required_people: int = 1
    description: str | None = None


@dataclass
class DataStore:
    performance_df: pd.DataFrame
    risk_df: pd.DataFrame
    assignment_df: pd.DataFrame
    cluster_df: pd.DataFrame
    latest_performance_df: pd.DataFrame
    latest_risk_df: pd.DataFrame
    latest_assignment_df: pd.DataFrame
    employee_profiles_df: pd.DataFrame
    performance_model: Pipeline
    risk_model: Pipeline
    assignment_model: Pipeline
    performance_features: list[str]
    risk_features: list[str]
    assignment_features: list[str]
    cluster_model: KMeans
    cluster_features: list[str]
    cluster_label_map: dict[int, str]
    task_catalog: list[dict[str, Any]]


def quarter_sort_key(value: Any) -> tuple[int, int]:
    text = str(value or "").strip()
    if "-" not in text or not text.startswith("Q"):
        return (0, 0)
    quarter_part, year_part = text.split("-", 1)
    try:
        return (int(year_part), int(quarter_part[1:]))
    except ValueError:
        return (0, 0)


def latest_by_quarter(df: pd.DataFrame, quarter_column: str) -> pd.DataFrame:
    if quarter_column not in df.columns:
        return df.copy()

    ranked = df.copy()
    ranked["_quarter_key"] = ranked[quarter_column].map(quarter_sort_key)
    ranked = ranked.sort_values(["EMP_ID", "_quarter_key"], ascending=[True, False])
    ranked = ranked.drop_duplicates("EMP_ID", keep="first").drop(columns=["_quarter_key"])
    return ranked


def initials(name: Any) -> str:
    parts = [part[:1] for part in str(name or "").split() if part]
    return "".join(parts[:2]).upper() or "NA"


def build_classifier(df: pd.DataFrame, target: str, exclude: set[str], estimator: Any) -> tuple[Pipeline, list[str]]:
    feature_columns = [column for column in df.columns if column not in exclude]
    X = df[feature_columns].copy()
    y = df[target].copy()

    numeric_columns = [column for column in feature_columns if pd.api.types.is_numeric_dtype(X[column])]
    categorical_columns = [column for column in feature_columns if column not in numeric_columns]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            ),
        ]
    )

    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("estimator", estimator)])
    pipeline.fit(X, y)
    return pipeline, feature_columns


def map_cluster_names(cluster_df: pd.DataFrame, predicted_cluster_column: str) -> dict[int, str]:
    stats = (
        cluster_df.groupby(predicted_cluster_column)[["skill_score", "kpi_ratio_mean", "avg_proj_rating"]]
        .mean()
        .reset_index()
    )
    stats["score"] = stats["skill_score"] * 0.5 + stats["kpi_ratio_mean"] * 0.4 + stats["avg_proj_rating"] * 10
    ordered_clusters = stats.sort_values("score", ascending=False)[predicted_cluster_column].tolist()
    labels = ["High Performer", "Core Team", "Growth Track"]
    return {cluster_id: labels[index] for index, cluster_id in enumerate(ordered_clusters)}


def normalize_performance(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in PERFORMANCE_LABEL_MAP:
        return PERFORMANCE_LABEL_MAP[text]
    if text == "average":
        return "Average"
    return "Average"


def parse_skill_tokens(text: Any) -> set[str]:
    raw = str(text or "").lower().replace("|", ",")
    tokens = [token.strip() for token in raw.split(",") if token.strip()]
    return set(tokens)


def skills_for_requirement(required_skill: str) -> list[str]:
    key = required_skill.strip().lower()
    if key in SKILL_ALIAS:
        return SKILL_ALIAS[key]
    if "," in key:
        return [token.strip() for token in key.split(",") if token.strip()]
    return [key]


def clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def detect_specialty(*values: Any) -> str | None:
    haystack = " | ".join(str(value or "").lower() for value in values)
    for specialty, keywords in SPECIALTY_KEYWORDS.items():
        if any(keyword in haystack for keyword in keywords):
            return specialty
    return None


def specialty_pool(profile_df: pd.DataFrame, request: TaskRecommendationRequest, required_people: int) -> pd.DataFrame:
    task_specialty = detect_specialty(request.department, request.title, request.project, request.required_skill)
    exact_department_matches = pd.DataFrame()
    if request.department:
        exact_department_matches = profile_df[profile_df["department"] == request.department].copy()

    if len(exact_department_matches) >= max(required_people, 3):
        return exact_department_matches

    if task_specialty is None:
        return exact_department_matches if len(exact_department_matches) > 0 else profile_df

    specialty_matches = profile_df[profile_df["specialty"] == task_specialty].copy()
    if len(specialty_matches) >= max(required_people, 3):
        return specialty_matches

    if len(exact_department_matches) > 0:
        return exact_department_matches

    return specialty_matches if len(specialty_matches) > 0 else profile_df


def build_task_catalog(assignment_df: pd.DataFrame) -> list[dict[str, Any]]:
    columns = [
        "TASK_ID",
        "Tên công việc_task",
        "Kỹ năng yêu cầu",
        "Cấp tối thiểu",
        "Độ phức tạp_task",
        "Ưu tiên_task",
        "Giờ ước tính_task",
        "Deadline (ngày)",
        "Số người cần",
        "Bộ phận_task",
    ]
    unique_tasks = assignment_df[columns].drop_duplicates("TASK_ID").copy()
    unique_tasks = unique_tasks.sort_values("TASK_ID")
    tasks: list[dict[str, Any]] = []
    for row in unique_tasks.to_dict(orient="records"):
        tasks.append(
            {
                "id": row["TASK_ID"],
                "name": row["Tên công việc_task"],
                "project": row["Bộ phận_task"],
                "skill": row["Kỹ năng yêu cầu"],
                "complexity": row["Độ phức tạp_task"],
                "priority": row["Ưu tiên_task"],
                "estimatedHours": int(row["Giờ ước tính_task"] or 0),
                "deadlineDays": int(row["Deadline (ngày)"] or 0),
                "requiredPeople": int(row["Số người cần"] or 1),
                "minLevel": row["Cấp tối thiểu"],
                "department": row["Bộ phận_task"],
            }
        )
    return tasks


def build_employee_profiles(
    cluster_df: pd.DataFrame,
    latest_risk_df: pd.DataFrame,
    latest_performance_df: pd.DataFrame,
    latest_assignment_df: pd.DataFrame,
    performance_model: Pipeline,
    performance_features: list[str],
    risk_model: Pipeline,
    risk_features: list[str],
    cluster_model: KMeans,
    cluster_features: list[str],
    cluster_label_map: dict[int, str],
) -> pd.DataFrame:
    base = cluster_df.copy()
    base = base.rename(
        columns={
            "Họ tên": "employee_name",
            "Bộ phận": "department",
            "Cấp độ": "level",
            "skill_score": "skill",
            "tenure_years": "cluster_tenure_years",
            "kpi_ratio_mean": "cluster_kpi_ratio_mean",
            "workload_mean": "cluster_workload_mean",
            "project_count": "cluster_project_count",
            "avg_proj_complexity": "cluster_avg_proj_complexity",
            "avg_proj_rating": "cluster_avg_proj_rating",
            "total_project_bugs": "cluster_total_project_bugs",
            "total_project_tasks": "cluster_total_project_tasks",
            "cert_count": "cluster_cert_count",
            "english_level_num": "cluster_english_level_num",
        }
    )

    risk_selected = latest_risk_df[
        [
            "EMP_ID",
            "Họ tên",
            "Vị trí",
            "Tỷ lệ KPI (%)",
            "KPI workload (%)",
            "Số năm KN",
            "risk_label",
        ]
    ].rename(
        columns={
            "Họ tên": "risk_name",
            "Vị trí": "role",
            "Tỷ lệ KPI (%)": "kpi",
            "KPI workload (%)": "workload",
            "Số năm KN": "experience",
        }
    )

    perf_selected = latest_performance_df[["EMP_ID", "perf_label_3"]].rename(columns={"perf_label_3": "actual_performance"})
    assign_selected = latest_assignment_df[
        [
            "EMP_ID",
            "Họ tên_emp",
            "Vị trí_emp",
            "Trình độ",
            "Số năm KN",
            "all_skills_text",
            "Kỹ năng chính",
            "Kỹ năng phụ",
            "level_num",
            "degree_num",
            "skill_score",
            "cert_count",
            "main_skill_count",
            "sub_skill_count",
            "english_level_num",
            "kpi_ratio_mean",
            "workload_mean",
            "leave_mean",
            "overload_rate",
            "project_count",
            "avg_proj_months",
            "avg_proj_complexity",
            "avg_proj_rating",
            "total_project_bugs",
            "total_project_tasks",
            "q_commit_count",
            "q_lines_added_mean",
            "q_lines_deleted_mean",
            "q_files_changed_mean",
            "q_review_cycles_commit",
            "q_revert_rate",
            "q_bug_count",
            "q_reopen_mean",
            "q_fix_hours_mean",
            "q_severity_mean",
            "q_review_count",
            "q_comments_mean",
            "q_critical_mean",
            "q_review_cycles_mean",
            "q_review_approved_rate",
            "q_review_score_mean",
            "Bộ phận_emp",
            "Cấp độ_emp",
            "quarter_label",
        ]
    ].rename(
        columns={
            "Họ tên_emp": "assign_name",
            "Vị trí_emp": "assign_role",
            "Số năm KN": "assign_experience",
            "Bộ phận_emp": "assign_department",
            "Cấp độ_emp": "assign_level",
        }
    )

    merged = base.merge(risk_selected, on="EMP_ID", how="left")
    merged = merged.merge(perf_selected, on="EMP_ID", how="left")
    merged = merged.merge(assign_selected, on="EMP_ID", how="left")

    merged["display_name"] = merged["risk_name"].fillna(merged["assign_name"]).fillna(merged["employee_name"]).fillna(merged["EMP_ID"])
    merged["role"] = merged["role"].fillna(merged["assign_role"]).fillna("Chưa xác định")
    merged["experience"] = merged["experience"].fillna(merged["assign_experience"]).fillna(0)
    merged["department"] = merged["department"].fillna(merged["assign_department"])
    merged["level"] = merged["level"].fillna(merged["assign_level"]).fillna("Unknown")
    merged["kpi"] = merged["kpi"].fillna(merged["kpi_ratio_mean"]).fillna(merged["cluster_kpi_ratio_mean"]).fillna(0)
    merged["workload"] = merged["workload"].fillna(merged["workload_mean"]).fillna(merged["cluster_workload_mean"]).fillna(0)
    merged["skill"] = merged["skill"].fillna(merged["skill_score"]).fillna(0)
    merged["avatar"] = merged["display_name"].map(initials)
    merged["specialty"] = merged.apply(
        lambda row: detect_specialty(row.get("department"), row.get("role"), row.get("all_skills_text")),
        axis=1,
    )

    risk_predictions = risk_model.predict_proba(latest_risk_df[risk_features])[:, 1]
    risk_map = dict(zip(latest_risk_df["EMP_ID"], risk_predictions))
    merged["risk_probability"] = merged["EMP_ID"].map(risk_map).fillna(0)
    risk_percentile = merged["risk_probability"].rank(pct=True, method="average").fillna(0)
    workload_factor = (merged["workload"].fillna(0) / 100.0).clip(lower=0, upper=1.2)
    kpi_factor = (1 - (merged["kpi"].fillna(0) / 100.0)).clip(lower=0, upper=1)
    overload_factor = (merged.get("overload_rate", 0) if "overload_rate" in merged else 0)
    merged["risk_display"] = (
        0.45 * risk_percentile
        + 0.3 * workload_factor.clip(upper=1)
        + 0.2 * kpi_factor
        + 0.05 * pd.Series(overload_factor).fillna(0).clip(lower=0, upper=1)
    ).clip(lower=0, upper=1)

    performance_predictions = performance_model.predict(latest_performance_df[performance_features])
    performance_map = dict(zip(latest_performance_df["EMP_ID"], performance_predictions))
    merged["predicted_performance"] = merged["EMP_ID"].map(performance_map).map(normalize_performance)
    merged["performance"] = merged["actual_performance"].map(normalize_performance).fillna(merged["predicted_performance"]).fillna("Average")

    predicted_clusters = cluster_model.predict(cluster_df[cluster_features])
    cluster_map = dict(zip(cluster_df["EMP_ID"], predicted_clusters))
    merged["cluster_id"] = merged["EMP_ID"].map(cluster_map)
    merged["cluster"] = merged["cluster_id"].map(cluster_label_map).fillna("Core Team")
    merged["cluster_numeric"] = merged["cluster_id"].fillna(-1).astype(int)

    return merged


def build_assignment_features(row: pd.Series, request: TaskRecommendationRequest) -> dict[str, Any]:
    required_skill_text = ", ".join(skills_for_requirement(request.required_skill))
    employee_skills = parse_skill_tokens(row.get("all_skills_text"))
    required_skills = parse_skill_tokens(required_skill_text)
    overlap = len(employee_skills & required_skills) / max(1, len(required_skills))
    minimum_level = LEVEL_TO_NUM.get(request.min_level, 2)
    employee_level_raw = row.get("level_num")
    if pd.isna(employee_level_raw):
        employee_level_raw = LEVEL_TO_NUM.get(str(row.get("level")), 0)
    employee_level = int(employee_level_raw or 0)
    level_fit = int(employee_level >= minimum_level)
    level_gap = employee_level - minimum_level
    workload = float(row.get("workload", row.get("workload_mean", 0)) or 0)
    workload_pressure = min(1.0, max(0.0, (workload / 100.0) + (request.estimated_hours / 160.0)))

    return {
        "Tên công việc": request.title,
        "Giờ ước tính": request.estimated_hours,
        "Workload tại thời điểm giao (%)": workload,
        "Skill fit": overlap,
        "Level fit": level_fit,
        "Độ phức tạp": request.complexity,
        "Ưu tiên": request.priority,
        "Độ phức tạp_num": COMPLEXITY_TO_NUM.get(request.complexity, 2),
        "Ưu tiên_num": PRIORITY_TO_NUM.get(request.priority, 2),
        "Tên công việc_task": request.title,
        "Kỹ năng yêu cầu": required_skill_text,
        "Cấp tối thiểu": request.min_level,
        "Cấp tối thiểu_num": minimum_level,
        "Độ phức tạp_task": request.complexity,
        "Độ phức tạp_num_task": COMPLEXITY_TO_NUM.get(request.complexity, 2),
        "Giờ ước tính_task": request.estimated_hours,
        "Ưu tiên_task": request.priority,
        "Ưu tiên_num_task": PRIORITY_TO_NUM.get(request.priority, 2),
        "Bộ phận_task": request.department or row.get("department") or "Chung",
        "Deadline (ngày)": request.deadline_days,
        "Số người cần": request.required_people,
        "skill_overlap_ratio": overlap,
        "level_gap": level_gap,
        "level_fit_rule": level_fit,
        "workload_pressure": workload_pressure,
        "quarter_label": row.get("quarter_label", "Q2-2026"),
    }


def load_store() -> DataStore:
    performance_df = pd.read_csv(PERF_DATASET)
    risk_df = pd.read_csv(RISK_DATASET)
    assignment_df = pd.read_csv(ASSIGNMENT_DATASET)
    cluster_df = pd.read_csv(CLUSTER_DATASET)

    latest_performance_df = latest_by_quarter(performance_df, "Kỳ đánh giá")
    latest_risk_df = latest_by_quarter(risk_df, "Kỳ đánh giá")
    latest_assignment_df = latest_by_quarter(assignment_df.rename(columns={"quarter_label": "Kỳ đánh giá"}), "Kỳ đánh giá").rename(
        columns={"Kỳ đánh giá": "quarter_label"}
    )

    performance_model, performance_features = build_classifier(
        performance_df,
        "perf_label_3",
        {
            "FB_ID",
            "EMP_ID",
            "Họ tên_x",
            "Họ tên_y",
            "objective_perf_score",
            "perf_label_3",
            "KPI xếp loại",
        },
        RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced_subsample",
            min_samples_leaf=2,
        ),
    )

    risk_model, risk_features = build_classifier(
        risk_df,
        "risk_label",
        {
            "EMP_ID",
            "Họ tên",
            "risk_label",
        },
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )

    assignment_model, assignment_features = build_classifier(
        assignment_df,
        "success_label",
        {
            "ASSIGN_ID",
            "TASK_ID",
            "EMP_ID",
            "Họ tên",
            "Họ tên_emp",
            "success_label",
            "Đúng hạn",
            "Số ngày trễ",
            "Điểm chất lượng đầu ra",
            "Điểm quản lý task",
            "Bị reassign",
            "Trạng thái assignment",
            "Kết quả assignment",
        },
        RandomForestClassifier(
            n_estimators=400,
            random_state=42,
            class_weight="balanced_subsample",
            min_samples_leaf=2,
        ),
    )

    cluster_features = [
        "tenure_years",
        "skill_score",
        "kpi_ratio_mean",
        "workload_mean",
        "project_count",
        "avg_proj_complexity",
        "avg_proj_rating",
        "total_project_bugs",
        "total_project_tasks",
        "cert_count",
        "english_level_num",
    ]
    cluster_model = KMeans(n_clusters=3, n_init=30, random_state=42)
    cluster_model.fit(cluster_df[cluster_features])
    cluster_assignments = cluster_model.predict(cluster_df[cluster_features])
    cluster_work = cluster_df.copy()
    cluster_work["predicted_cluster"] = cluster_assignments
    cluster_label_map = map_cluster_names(cluster_work, "predicted_cluster")

    employee_profiles_df = build_employee_profiles(
        cluster_df,
        latest_risk_df,
        latest_performance_df,
        latest_assignment_df,
        performance_model,
        performance_features,
        risk_model,
        risk_features,
        cluster_model,
        cluster_features,
        cluster_label_map,
    )

    task_catalog = build_task_catalog(assignment_df)

    return DataStore(
        performance_df=performance_df,
        risk_df=risk_df,
        assignment_df=assignment_df,
        cluster_df=cluster_df,
        latest_performance_df=latest_performance_df,
        latest_risk_df=latest_risk_df,
        latest_assignment_df=latest_assignment_df,
        employee_profiles_df=employee_profiles_df,
        performance_model=performance_model,
        risk_model=risk_model,
        assignment_model=assignment_model,
        performance_features=performance_features,
        risk_features=risk_features,
        assignment_features=assignment_features,
        cluster_model=cluster_model,
        cluster_features=cluster_features,
        cluster_label_map=cluster_label_map,
        task_catalog=task_catalog,
    )


store = load_store()
app = FastAPI(title="HRM Data API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def employee_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in store.employee_profiles_df.to_dict(orient="records"):
        records.append(
            {
                "id": row["EMP_ID"],
                "name": row["display_name"],
                "role": row["role"],
                "department": row["department"],
                "level": row["level"],
                "experience": round(float(row.get("experience", 0) or 0), 1),
                "kpi": round(float(row.get("kpi", 0) or 0), 2),
                "skill": round(float(row.get("skill", 0) or 0), 2),
                "workload": round(float(row.get("workload", 0) or 0), 2),
                "risk": round(float(row.get("risk_display", 0) or 0), 4),
                "rawRisk": round(float(row.get("risk_probability", 0) or 0), 4),
                "cluster": row["cluster"],
                "clusterNumeric": int(row.get("cluster_numeric", -1)),
                "performance": row["performance"],
                "avatar": row["avatar"],
            }
        )
    return records


def recommend_for_request(request: TaskRecommendationRequest) -> list[dict[str, Any]]:
    candidate_rows: list[dict[str, Any]] = []
    profile_df = specialty_pool(store.employee_profiles_df.copy(), request, request.required_people)

    for _, row in profile_df.iterrows():
        feature_row = {feature: row.get(feature) for feature in store.assignment_features}
        feature_row.update(build_assignment_features(row, request))
        candidate_rows.append(feature_row)

    prediction_frame = pd.DataFrame(candidate_rows)
    probabilities = store.assignment_model.predict_proba(prediction_frame[store.assignment_features])[:, 1]

    ranked: list[dict[str, Any]] = []
    for row_dict, probability in zip(profile_df.to_dict(orient="records"), probabilities):
        required_skill_text = ", ".join(skills_for_requirement(request.required_skill))
        skill_overlap = len(parse_skill_tokens(row_dict.get("all_skills_text")) & parse_skill_tokens(required_skill_text)) / max(
            1, len(parse_skill_tokens(required_skill_text))
        )
        workload = float(row_dict.get("workload", 0) or 0)
        display_risk = float(row_dict.get("risk_display", 0) or 0)
        level_fit = int(LEVEL_TO_NUM.get(str(row_dict.get("level")), 0) >= LEVEL_TO_NUM.get(request.min_level, 0))
        task_specialty = detect_specialty(request.department, request.title, request.project, request.required_skill)
        employee_specialty = row_dict.get("specialty")
        specialty_match = int(task_specialty is None or employee_specialty == task_specialty)
        department_match = int(request.department is not None and row_dict.get("department") == request.department)
        capacity_score = clamp(1 - (workload / 100.0))
        risk_component = clamp(1 - display_risk)
        blended_score = (
            0.28 * float(probability)
            + 0.22 * float(skill_overlap)
            + 0.1 * float(level_fit)
            + 0.18 * float(specialty_match)
            + 0.12 * float(department_match)
            + 0.05 * capacity_score
            + 0.05 * risk_component
        )
        if specialty_match == 0:
            blended_score *= 0.2
        elif skill_overlap == 0 and department_match == 0:
            blended_score *= 0.5
        ranked.append(
            {
                "id": row_dict["EMP_ID"],
                "name": row_dict["display_name"],
                "role": row_dict["role"],
                "department": row_dict["department"],
                "level": row_dict["level"],
                "kpi": round(float(row_dict.get("kpi", 0) or 0), 2),
                "skill": round(float(row_dict.get("skill", 0) or 0), 2),
                "workload": round(workload, 2),
                "risk": round(display_risk, 4),
                "rawRisk": round(float(row_dict.get("risk_probability", 0) or 0), 4),
                "avatar": row_dict["avatar"],
                "score": int(round(blended_score * 100)),
                "successProbability": round(float(probability), 4),
                "skillOverlap": round(float(skill_overlap), 4),
                "levelFit": level_fit,
                "specialtyMatch": specialty_match,
                "departmentMatch": department_match,
            }
        )

    ranked.sort(
        key=lambda item: (
            item["score"],
            item["departmentMatch"],
            item["specialtyMatch"],
            item["skillOverlap"],
            item["successProbability"],
            -item["risk"],
            item["kpi"],
        ),
        reverse=True,
    )
    positive_overlap_ranked = [item for item in ranked if item["skillOverlap"] > 0]
    if len(positive_overlap_ranked) >= max(request.required_people, 3):
        ranked = positive_overlap_ranked
    return ranked[:5]


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "employees": len(store.employee_profiles_df), "tasks": len(store.task_catalog)}


@app.get("/api/employees")
def get_employees() -> list[dict[str, Any]]:
    return employee_records()


@app.get("/api/dashboard/hr")
def get_hr_dashboard() -> dict[str, Any]:
    employees = employee_records()
    avg_kpi = round(float(np.mean([employee["kpi"] for employee in employees])), 1)
    performance_counts = pd.Series([employee["performance"] for employee in employees]).value_counts().to_dict()
    kpi_by_department = (
        pd.DataFrame(employees).groupby("department")["kpi"].mean().round(1).reset_index().rename(columns={"kpi": "value"})
    )
    department_short_map = {
        "Khối Sản xuất - Lập trình viên": "Developer",
        "Khối Sản xuất - Thiết kế (UI/UX, Game designer)": "UIUX",
        "Khối Sản xuất - Kiểm thử (Tester)": "Tester",
        "Khối Sản xuất - Phân tích nghiệp vụ (BA)": "BA",
        "Khối Sản xuất - Quản lý dự án (PM)": "PM",
        "Khối hỗ trợ": "Support",
        "Khối Kinh doanh": "Sales",
    }
    top_risk = max(employees, key=lambda employee: employee["risk"])
    top_employees = sorted(employees, key=lambda employee: employee["kpi"], reverse=True)[:8]

    return {
        "summary": {
            "totalEmployees": len(employees),
            "avgKpi": avg_kpi,
            "excellent": int(performance_counts.get("Excellent", 0)),
            "risk": int(performance_counts.get("Risk", 0)),
        },
        "performanceDist": [
            {"name": name, "value": int(performance_counts.get(name, 0))}
            for name in ["Excellent", "Good", "Average", "Risk"]
        ],
        "kpiByDept": [
            {
                "department": row["department"],
                "shortDepartment": department_short_map.get(row["department"], row["department"]),
                "kpi": row["value"],
            }
            for row in kpi_by_department.to_dict(orient="records")
        ],
        "employees": employees,
        "topRisk": top_risk,
        "topEmployees": top_employees,
    }


@app.get("/api/dashboard/pm")
def get_pm_dashboard(task_id: str | None = Query(default=None)) -> dict[str, Any]:
    selected_task = next((task for task in store.task_catalog if task["id"] == task_id), None) if task_id else None
    if selected_task is None:
        selected_task = store.task_catalog[0]

    recommendation_request = TaskRecommendationRequest(
        title=selected_task["name"],
        project=selected_task["project"],
        complexity=selected_task["complexity"],
        required_skill=selected_task["skill"] if selected_task["skill"] else "fullstack",
        min_level=selected_task["minLevel"],
        deadline_days=selected_task["deadlineDays"],
        estimated_hours=selected_task["estimatedHours"],
        priority=selected_task["priority"],
        department=selected_task["department"],
        required_people=selected_task["requiredPeople"],
    )

    recommendations = recommend_for_request(recommendation_request)
    employees = employee_records()
    team_utilization = round(float(np.mean([employee["workload"] for employee in employees])), 1)
    risk_data = sorted(employees, key=lambda employee: employee["risk"], reverse=True)

    return {
        "summary": {
            "openTasks": len(store.task_catalog),
            "assigned": int(store.assignment_df["ASSIGN_ID"].nunique()),
            "riskAlerts": int(sum(1 for employee in employees if employee["risk"] >= 0.5)),
            "teamUtilization": team_utilization,
        },
        "tasks": store.task_catalog,
        "selectedTaskId": selected_task["id"],
        "recommendations": recommendations,
        "riskData": risk_data,
    }


@app.get("/api/clusters")
def get_clusters() -> dict[str, Any]:
    employees = employee_records()
    cluster_counts = pd.Series([employee["cluster"] for employee in employees]).value_counts().to_dict()
    groups = [{"name": name, "count": int(count)} for name, count in cluster_counts.items()]
    return {"groups": groups, "employees": employees}


@app.get("/api/admin/summary")
def get_admin_summary() -> dict[str, Any]:
    employees = employee_records()
    departments = sorted({employee["department"] for employee in employees})
    return {
        "totalEmployees": len(employees),
        "departments": len(departments),
        "highRiskEmployees": int(sum(1 for employee in employees if employee["risk"] >= 0.5)),
        "tasks": len(store.task_catalog),
    }


@app.post("/api/recommend-assignment")
def recommend_assignment(request: TaskRecommendationRequest) -> dict[str, Any]:
    recommendations = recommend_for_request(request)
    if not recommendations:
        raise HTTPException(status_code=404, detail="No employee recommendations available")

    top_candidate = recommendations[0]
    return {
        "recommendations": recommendations,
        "insight": {
            "topCandidate": top_candidate,
            "averageSuccessScore": round(float(np.mean([candidate["score"] for candidate in recommendations])), 1),
        },
    }
