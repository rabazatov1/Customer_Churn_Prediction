# Customer Churn Prediction

Прогноз оттока клиентов телеком-компании — бинарная классификация на табличных данных.

**Метрика:** ROC-AUC  
**Лучшая модель:** CatBoost — valid ROC-AUC ≈ **0.856**

## Задача

По данным о клиенте (стаж, траты, подключённые услуги, тип контракта) предсказать вероятность оттока. Датасет — публичные данные в стиле [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

## Структура

```
├── churn_prediction.ipynb
├── train.csv
├── test.csv
├── submission.csv
├── requirements.txt
└── README.md
```

## Запуск

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook churn_prediction.ipynb
```

## Pipeline

1. **EDA** — распределения признаков, дисбаланс классов (~26% оттока)
2. **Очистка** — заполнение пустых `TotalSpent` у новых клиентов
3. **Logistic Regression** — baseline, ROC-AUC ≈ 0.845
4. **CatBoost** — grid search по `iterations` / `learning_rate`, ROC-AUC ≈ 0.856
5. **Submission** — вероятности класса 1 в `submission.csv`

## Результаты

| Модель | ROC-AUC |
|--------|---------|
| Logistic Regression | 0.845 (5-fold CV) |
| CatBoost (tuned) | 0.856 (valid) |

## Стек

Python · pandas · scikit-learn · CatBoost · matplotlib · seaborn
