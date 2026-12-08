# NASA Defect Study — реплікація Menzies et al. (2007)

**Питання дослідження (1 речення):** Чи зберігається позитивний зв'язок між цикломатичною складністю коду (`v(G)`) та ймовірністю наявності дефектів у модулі (`defects`), виявлений на супутниковому ПЗ NASA `pc1` (Menzies et al., 2007), якщо замість чорних скриньок класифікації використати інтерпретовану лінійну регресію з робастними похибками та врахувати розмір модуля (`loc`)?

**Реплікована стаття:** Menzies, T., Greenwald, J., & Frank, A. (2007). *Data Mining Static Code Attributes to Learn Defect Predictors*. IEEE Transactions on Software Engineering, 33(1), 2–13. https://doi.org/10.1109/TSE.2007.256941

**Трек:** Реплікація (переаналіз `pc1` + розширення на суміжний проєкт `pc3`).
**Фіксований генератор випадкових чисел:** `RANDOM_STATE = 42` (у всіх скриптах і ноутбуках).

---

## Структура репозиторію

```
nasa-defect-study/
├── data/
│   ├── raw/                 # сирі дані з OpenML (НЕ змінювати) + MANIFEST.json (SHA-256)
│   └── processed/           # pc1_clean.csv, pc3_clean.csv
├── notebooks/
│   ├── 01_eda.ipynb         # EDA, аудит якості даних, підготовка *_clean.csv
│   ├── 02_regression.ipynb  # OLS-LPM (HC3) M1–M4, VIF, діагностика, 5-fold CV (ML)
│   └── 03_robustness.ipynb  # 5 перевірок стійкості + 2 плацебо-тести + H1–H3
├── outputs/
│   ├── tables/              # усі підсумкові CSV-таблиці
│   └── figures/             # графіки у PNG та інтерактивному HTML
├── docs/
│   ├── research_plan.md     # pre-registration (зафіксовано до моделювання)
│   ├── data_passport.md     # паспорт даних та список 9 вад
│   └── final_report.md      # фінальний звіт дослідження
├── src/
│   ├── download_data.py     # завантаження OpenML pc1 (id=1068) та pc3 (id=1050)
│   ├── analysis_utils.py    # спільні функції оцінювання, VIF та візуалізації
│   ├── build_notebooks.py   # генератор ноутбуків
│   ├── nb_regression.py     # комірки 02_regression.ipynb
│   └── nb_robustness.py     # комірки 03_robustness.ipynb
├── presentation/
├── requirements.txt
└── README.md
```

---

## Версії пакетів та оточення

- **Python:** `3.9.6` (`RANDOM_STATE = 42`)
- **Ключові пакети** (зафіксовано в `requirements.txt`):
  - `pandas==2.3.3`, `numpy==2.0.2`, `scipy==1.13.1`
  - `statsmodels==0.14.6`, `scikit-learn==1.6.1`
  - `plotly==7.1.0`, `kaleido==1.5.2`
  - `jupyter==1.1.1`, `nbformat==5.10.4`, `nbconvert==7.17.2`, `ipykernel==6.31.0`

---

## Покрокова інструкція відтворення

### 1. Встановлення залежностей
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Завантаження даних з OpenML
Скрипт `src/download_data.py` завантажує через `sklearn.datasets.fetch_openml` набори:
- **NASA `pc1`** (`data_id=1068`, 1109 спостережень, 21 метрика + `defects`) → `data/raw/pc1_raw.csv`
- **NASA `pc3`** (`data_id=1050`, 1563 спостереження, 37 метрик + `c`) → `data/raw/pc3_raw.csv`

Сирі файли є незмінними (контрольні суми зберігаються в `data/raw/MANIFEST.json`):
```bash
python src/download_data.py
```

### 3. Порядок запуску ноутбуків та час виконання
Ноутбуки запускаються послідовно з директорії `notebooks/` (сумарний час повного прогону з нуля — **~60 секунд**):

| Порядок | Ноутбук | Що робить | Виміряний час |
|---:|---|---|---:|
| 1 | `01_eda.ipynb` | Гармонізація `pc1`/`pc3`, аудит якості, EDA-таблиці та графіки, збереження `*_clean.csv` | ~21 с |
| 2 | `02_regression.ipynb` | LPM (OLS + HC3) M1–M4, VIF, діагностика залишків, 5-fold CV (`LogReg`, `RF`) | ~24 с |
| 3 | `03_robustness.ipynb` | 5 перевірок стійкості (включно з `pc3`), плацебо (1000 пермутацій + шум), підсумок H1–H3 | ~15 с |

Команда для повного автоматичного відтворення:
```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_regression.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_robustness.ipynb
```

---

## Ключові документи

- План дослідження (pre-registration): [docs/research_plan.md](docs/research_plan.md)
- Паспорт даних: [docs/data_passport.md](docs/data_passport.md)
- Фінальний звіт: [docs/final_report.md](docs/final_report.md)
