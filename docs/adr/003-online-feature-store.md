# ADR-003: Online Feature Store у Neon PostgreSQL + TTL Cache
- **Контекст:** Передача rolling-ознак клієнтом у JSON створює training-serving skew.
- **Рішення:** Матеріалізувати `zone_online_features` у CT-пайплайні (`v0.4`) і виконувати `<5 ms` lookup на боці FastAPI з TTL-кешем та graceful fallback (`v0.5`).
- **Наслідки:** Клієнт шле лише сирі параметри події; архітектура ідентична Uber Michelangelo / Feast.
