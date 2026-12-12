# ADR-001: Вибір Polars + DuckDB замість Pandas для хмарного Data Engineering
- **Контекст:** Повний місяць NYC TLC містить ~3M рядків; Pandas споживає 278.8 MB Python heap і працює 0.78 с на одній агрегації.
- **Рішення:** Використовувати **Polars LazyFrame** (`5.64×` швидше, `0.04 MB` Python heap) для PIT feature engineering та **DuckDB** для SQL/out-of-core запитів.
- **Наслідки:** Зменшено RAM контейнерів у хмарі та прискорено CI/CD у >5×.
