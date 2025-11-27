from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
from fastapi.middleware.cors import CORSMiddleware

# ======================
# تحميل الموديل و preprocessing
# ======================
xgb_model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
ohe = joblib.load("ohe.pkl")
numeric_cols = joblib.load("numeric_cols.pkl")  # تأكد إنه يحتوي IncomePerCapErr
ohe_cols = joblib.load("ohe_cols.pkl")



# ======================
# FastAPI instance
# ======================
app = FastAPI(title="IncomePerCap Predictor")
# ======================
# CORS FIX
# ======================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # اسمح لكل المواقع
    allow_credentials=True,
    allow_methods=["*"],   # اسمح بكل الميثود
    allow_headers=["*"],   # اسمح بكل الهيدرز
)

# ======================
# Input Model
# ======================
class InputData(BaseModel):
    TotalPop: float
    Men: float
    Women: float
    Hispanic: float
    White: float
    Black: float
    Native: float
    Asian: float
    Pacific: float
    Citizen: float
    Poverty: float
    ChildPoverty: float
    Professional: float
    Service: float
    Office: float
    Construction: float
    Production: float
    Drive: float
    Carpool: float
    Transit: float
    Walk: float
    OtherTransp: float
    WorkAtHome: float
    MeanCommute: float
    Employed: float
    PrivateWork: float
    PublicWork: float
    SelfEmployed: float
    FamilyWork: float
    Unemployment: float
    IncomePerCapErr: float   # ✅ العمود موجود دلوقتي
    State: str
    County: str

# ======================
# Route رئيسي
# ======================
@app.get("/")
def home():
    return {"message": "API is working!"}

# ======================
# Route للتوقع
# ======================
@app.post("/predict")
def predict(data: InputData):
    try:
        # تحويل البيانات لـ DataFrame
        df = pd.DataFrame([data.dict()])

        # Numeric
        df_numeric = df[numeric_cols].copy()
        df_numeric.fillna(0, inplace=True)
        df_numeric_scaled = scaler.transform(df_numeric)
        df_numeric_scaled = pd.DataFrame(df_numeric_scaled, columns=numeric_cols)

        # Categorical
        df_cat = df[['State','County']].copy()
        df_cat_ohe = ohe.transform(df_cat)
        df_cat_ohe = pd.DataFrame(df_cat_ohe, columns=ohe_cols)

        # دمج numeric + categorical
        X = pd.concat([df_numeric_scaled, df_cat_ohe], axis=1)

        # Prediction
        pred = xgb_model.predict(X)[0]
        return {"IncomePerCap": float(pred)}

    except Exception as e:
        return {"error": str(e)}
