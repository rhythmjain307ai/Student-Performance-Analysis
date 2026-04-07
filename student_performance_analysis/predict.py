import sys
import json
import os
import joblib
import numpy as np
import pandas as pd

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')

def load_models():
    rf_model  = joblib.load(os.path.join(MODELS_DIR, 'random_forest.pkl'))
    scaler    = joblib.load(os.path.join(MODELS_DIR, 'scaler.pkl'))
    le_dict   = joblib.load(os.path.join(MODELS_DIR, 'label_encoders.pkl'))
    features  = joblib.load(os.path.join(MODELS_DIR, 'feature_names.pkl'))
    return rf_model, scaler, le_dict, features

def encode_value(le_dict, col, value):
    le = le_dict.get(col)
    if le is None:
        return value
    classes = list(le.classes_)
    if str(value) in classes:
        return int(le.transform([str(value)])[0])
    # Fallback: return 0
    return 0

def predict(data):
    rf_model, scaler, le_dict, features = load_models()

    gender       = data.get('gender', 'Male')
    attendance   = float(data.get('attendance', 80))
    study_hours  = float(data.get('studyHours', 15))
    prev_grade   = float(data.get('prevGrade', 70))
    extra_curr   = float(data.get('extraCurricular', 1))
    parent_sup   = data.get('parentSupport', 'Medium')
    online_cls   = data.get('onlineClasses', 'False')

    online_str = 'True' if str(online_cls).lower() in ('true', '1', 'yes') else 'False'

    row = {
        'Gender':         encode_value(le_dict, 'Gender', gender),
        'Attendance':     attendance,
        'StudyHours':     study_hours,
        'PrevGrade':      prev_grade,
        'ExtraCurricular':extra_curr,
        'ParentSupport':  encode_value(le_dict, 'ParentSupport', parent_sup),
        'OnlineClasses':  encode_value(le_dict, 'OnlineClasses', online_str),
    }

    X = pd.DataFrame([{f: row[f] for f in features}])
    X_scaled = scaler.transform(X)
    predicted_grade = float(rf_model.predict(X_scaled)[0])
    predicted_grade = round(min(max(predicted_grade, 0), 100), 1)
    passed = predicted_grade >= 60

    # Simple confidence: spread of tree predictions
    tree_preds = np.array([tree.predict(X_scaled)[0] for tree in rf_model.estimators_])
    std_dev = float(np.std(tree_preds))
    confidence = round(max(0, min(100, 100 - std_dev * 2)), 1)

    # Letter grade
    if predicted_grade >= 90:
        letter = 'A'
    elif predicted_grade >= 80:
        letter = 'B'
    elif predicted_grade >= 70:
        letter = 'C'
    elif predicted_grade >= 60:
        letter = 'D'
    else:
        letter = 'F'

    return {
        'predictedGrade': predicted_grade,
        'letterGrade':    letter,
        'passed':         passed,
        'confidence':     confidence,
    }

if __name__ == '__main__':
    try:
        raw = sys.stdin.read()
        data = json.loads(raw)
        result = predict(data)
        print(json.dumps(result))
    except Exception as e:
        print(json.dumps({'error': str(e)}), file=sys.stderr)
        sys.exit(1)
