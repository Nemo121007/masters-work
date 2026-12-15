# Обзор литературы: онлайн-детекция ошибок позиционирования в GPS-телеметрии судна

Собран 2026-12-04 поиском в сети (вспомогательный агент). Пометки: **[П]** — библиография подтверждена поиском;
**[Н]** — приведено по памяти, перед цитированием проверить. Содержание большинства работ известно по аннотациям;
препринты arXiv 2026 года не рецензированы. Полные тексты Park et al., Raymaker et al. и статьи Sensors 2016
прочитать не удалось.

Виды аномалий в постановке: (а) одиночные скачки и короткие серии; (б) длинные эпизоды со сдвигом на километры
и хаотичным дрожанием; (в) «застывшая» позиция; (г) точки на суше.

> **VIP-16 (2026-12-15):** источник для мотивации — `docs/papers/SeaSpoofFinder – Potential GNSS Spoofing Event.pdf`
> (Winkel et al., SeaSpoofFinder), а не Park et al. Локальный PDF используется для обоснования актуальности
> (выявление потенциальных GNSS-спуфинг-событий и проблемных районов по судовым данным); `report/report.tex`
> по этому поводу не менялся.

## 1. Кинематические правила и фильтры

| Подход | Работы | Онлайн | Ловит | Где ломается |
| --- | --- | --- | --- | --- |
| Пороги скорости, ускорения, поворота; правило «скорость–расстояние–угол» | Zhao, Shi, Yang 2018 [П]; Paulig, Okhrin 2024 [П]; Freitas et al. 2008 [П] | да, O(1) | (а), вход и выход (б) | внутри (б) дрожание укладывается в порог; сравнение с предыдущей сырой точкой после скачка бракует хорошие точки; (в) не ловится |
| Фильтр Калмана с проверкой инновации (NIS, χ²) | Chang 2014 [П]; Oliva, Mazzá, Setola 2026 [П]; Bar-Shalom, Li, Kirubarajan 2001 [Н] | да, O(1) | (а), вход в (б) | при длинной серии ковариация растёт и проверка «открывается», либо фильтр уходит за аномалией |
| Робастные фильтры: Huber, Student-t, вариационный Байес, обобщённый Байес (WoLF) | Agamennoni, Nieto, Nebot 2012 [П]; Huang et al. 2017 [П]; Duran-Martin et al. 2024 [П]; Roth et al. 2013 [Н] | да | (а), короткие серии | длинные серии со смещением нарушают предположение о независимых выбросах |
| IMM, переключаемый фильтр Калмана, фильтр частиц с состоянием датчика | Mustaev et al. 2024 [П]; Rapoport, Oshman 2005 [П]; Blom, Bar-Shalom 1988 [Н] | да, 2–4 фильтра | (а), (б), (в) | чувствителен к заданию режимов; режим «смещение» должен оценивать само смещение |
| Сглаживание с фиксированным запаздыванием | Jonsen et al. 2020 [П]; Särkkä 2013 [Н] | да, с задержкой | (а), границы (б) | эпизоды длиннее запаздывания |
| Согласованность независимых признаков (аналог RAIM без псевдодальностей) | Park, Cho, Son 2026 [П]; Winkel et al. 2026 [П] | да | (г), часть (б) | в работах — согласованность между судами; для одного судна недоступна |

## 2. Обнаружение точек смены режима

| Подход | Работы | Замечания |
| --- | --- | --- |
| CUSUM и GLR по инновациям | Tanıl et al. 2018 [П]; d'Afflisio, Braca, Willett 2021 [П]; Page 1954, Basseville, Nikiforov 1993 [Н] | ловят устойчивое смещение и медленный увод; фильтр не должен обновляться подозрительными точками |
| BOCPD и робастный BOCPD (β-дивергенция) | Adams, MacKay 2007 [П]; Knoblauch, Jewson, Damoulas 2018 [П] | применять к остаткам, а не к координатам; робастный вариант отделяет (а) от (б) |
| HMM, SLDS, сегментация | см. переключаемый фильтр Калмана | HMM по признакам с фиксированным запаздыванием — дешёвый автомат доверия |

## 3. Классическое машинное обучение и очистка траекторий

- Isolation Forest, LOF, One-Class SVM по оконным признакам: Wolsing et al. 2022 [П] (обзор 44 работ); arXiv
  2605.30388 [П по сниппету]; Liu, Ting, Zhou 2008 [Н]. Ломаются, если эпизоды (б) занимают заметную долю ряда.
- Бустинг и случайный лес по оконным признакам: специализированной работы по ошибкам позиционирования судна не
  найдено; стандартный приём. Риск — переобучение на конкретные эпизоды.
- Очистка траекторий: Zheng 2015 [П]; Sensors 2016, 16(12), 2036 [П по названию]; arXiv 2304.07420 [П по сниппету].
  Большинство методов пакетные; причинными их делает формулировка «от последней принятой точки».

## 4. Глубокое обучение

- Вероятностные рекуррентные модели и автоэнкодеры: Nguyen et al. 2021, GeoTrackNet [П]; Maganaris,
  Protopapadakis, Doulamis 2024 [П]; Nguyen, Fablet, TrAISformer [П по сниппету]. Цель работ — аномальное
  поведение, а не ошибки датчика; выигрыш перед фильтром Калмана на одном судне с шагом 10 с не показан;
  авторегрессионная модель «привыкает» к смещённой траектории так же, как фильтр Калмана.
- Самообучение и контрастное предобучение: работ по GPS-ошибкам судов не найдено.
- Обзоры: Wolsing et al. 2022 [П]; Xie et al. 2025 [П]; Yang et al. 2024 [П по сниппету].

## 5. Спуфинг и глушение по AIS, автоматы доверия

- Winkel et al. 2026, SeaSpoofFinder [П, текст прочитан]: скачок по расстоянию и скорости, отброс осевых
  скачков (битовые ошибки) и нулевых координат; затем согласованность между судами. Возвратные скачки и разрывы
  покрытия имитируют спуфинг.
- Park, Cho, Son 2026 [П]: сначала устраняются артефакты связи (в том числе повторно переданные устаревшие
  данные — аналог (в)), затем кинематическая несогласованность и разрывы.
- Raymaker et al. 2026 [П]: отклонение позиции от прогноза фильтра Калмана больше 5 км и скорость выше 60 узлов
  (по сниппету).
- Kontopoulos et al. 2018, 2020 [П]; C4ADS 2019 [П] (суда «в аэропортах» и на суше).
- «Последняя доверенная точка» и достижимость: канонической статьи нет; идея — в сегментации (Miller et al. 2018
  [П по сниппету]) и в правиле «счётчик отвергнутых измерений → фильтр потерян → повторный захват» (патент
  US 8594927 [П по сниппету]).

## 6. Сильное базовое решение очистки траекторий судов

1. Проверка допустимости: диапазон координат, не (0, 0), дубликаты, метки времени.
2. Порог скорости между точками: 30 узлов (Paulig, Okhrin), 50 узлов и ускорение больше 1 м/с² (arXiv 2601.20211),
   1.3 паспортной скорости (arXiv 2610.01008), 99-й перцентиль скоростей (arXiv 1910.05424).
3. Пороги изменения скорости, ускорения, скорости поворота.
4. Разрезание на сегменты при нарушении порога или разрыве, отброс коротких сегментов.

Слабость: суда «прыгают, идут по правдоподобной траектории и прыгают обратно» — отсюда сегментация вместо
поточечной фильтрации.

## 7. Метрики и протоколы

- Поточечные F1 и MCC — честная основа, но длинные эпизоды доминируют: нужен отчёт по событиям.
- Point-adjust не использовать: Kim et al. 2022 [П].
- Интервальные метрики: Tatbul et al. 2018 [П]; Huet, Navarro, Rossi 2022 [П].
- Задержка: доля событий, обнаруженных за 5 минут, медианная задержка, ложные события в сутки.
- Качество эталонов: Wu, Keogh 2021 [П]; порог — только на обучающей выборке.

## 8. «Фильтр сопровождает аномалию»

Механизм: при отбрасывании измерений ковариация растёт, проверка расширяется, фильтр принимает смещённую точку;
дальше инновации снова белые. Стратегии: счётчик отвергнутых измерений и отдельный режим повторного захвата;
накопительные мониторы инноваций (Tanıl et al. 2018; Kujur, Khanafseh, Pervan 2024 [П по сниппету]);
переключаемый фильтр Калмана; сегментация с отдельной траекторией аномального участка. Вывод: держать
замороженную доверенную гипотезу (последнее доверенное состояние и конус достижимости) и кандидатный фильтр;
кандидат принимается при гладком ходе в течение K минут, достижимости, нормальном числе спутников, точке в воде.
Работ по длительному сдвигу для одного приёмника без ИНС почти нет; теоретический предел незаметного увода —
около 200 м (Oliva et al. 2026).

## 9. Список методов к проверке (по убыванию приоритета)

1. Правила допустимости и детектор застывшей точки.
2. Скорость и достижимость от последней доверенной точки.
3. Конечный автомат доверия с гистерезисом.
4. Фильтр Калмана с χ²-проверкой, пропуском обновления и счётчиком отказов.
5. Решение с фиксированным запаздыванием (до 30 будущих точек).
6. Переключаемый фильтр Калмана или IMM с режимами «норма / выброс / смещение / застыл».
7. CUSUM или оконная сумма NIS по инновациям замороженного доверенного фильтра.
8. WoLF (обобщённый Байес).
9. Student-t фильтр с вариационным Байесом.
10. Схема «доверенная траектория и кандидат» с проверкой возврата.
11. Градиентный бустинг по причинным оконным признакам.
12. Isolation Forest на тех же признаках.
13. Робастный BOCPD по остаткам.
14. Правило «скорость–расстояние–угол», остаток к скользящей медиане (фильтр Хэмпела).
15. Малая GRU-модель (автоэнкодер или прогноз) — контрольный эксперимент.

## Источники

- Zhao L., Shi G., Yang J. (2018). Ship Trajectories Pre-processing Based on AIS Data. J. Navigation 71(5). https://doi.org/10.1017/S0373463318000188
- Paulig N., Okhrin O. (2024). An open-source framework for data-driven trajectory extraction from AIS data. https://arxiv.org/abs/2407.04402
- Freitas C. et al. (2008). A simple new algorithm to filter marine mammal Argos locations. https://doi.org/10.1111/j.1748-7692.2007.00180.x
- Jonsen I. D. et al. (2020). A continuous-time state-space model for rapid quality control of Argos locations. https://doi.org/10.1186/s40462-020-00217-7
- Zheng Y. (2015). Trajectory Data Mining: An Overview. https://doi.org/10.1145/2743025
- Trend-Residual Dual Modeling for Detection of Outliers in Low-Cost GPS Trajectories (2016). https://www.mdpi.com/1424-8220/16/12/2036
- An elaborated pattern-based method of identifying data oscillations. https://arxiv.org/abs/2304.07420
- Препринты с порогами: https://arxiv.org/abs/2610.01008 ; https://arxiv.org/abs/2601.20211 ; https://arxiv.org/abs/1910.05424
- Miller et al. (2018). Frontiers in Marine Science. https://www.frontiersin.org/journals/marine-science/articles/10.3389/fmars.2018.00240
- Chang G. (2014). Robust Kalman filtering based on Mahalanobis distance. https://doi.org/10.1007/s00190-013-0690-8
- Agamennoni G., Nieto J. I., Nebot E. M. (2012). Approximate Inference in State-Space Models with Heavy-Tailed Noise. https://doi.org/10.1109/TSP.2012.2208106
- Huang Y. et al. (2017). A Novel Robust Student's t-Based Kalman Filter. https://doi.org/10.1109/TAES.2017.2651684
- Duran-Martin G. et al. (2024). Outlier-robust Kalman Filtering through Generalised Bayes. https://arxiv.org/abs/2405.05646
- Li et al. (2025). Variational Robust Kalman Filters: A Unified Framework. https://arxiv.org/abs/2512.15419
- Mustaev et al. (2024). A switching Kalman filter approach to online mitigation of sensor corruption. https://arxiv.org/abs/2412.06601
- Патент US 8594927. https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8594927
- Adams R. P., MacKay D. J. C. (2007). Bayesian Online Changepoint Detection. https://arxiv.org/abs/0710.3742
- Knoblauch J., Jewson J., Damoulas T. (2018). Doubly Robust Bayesian Inference for Non-Stationary Streaming Data. https://arxiv.org/abs/1806.02261
- Tanıl Ç. et al. (2018). An INS Monitor to Detect GNSS Spoofers. IEEE TAES 54(1) (DOI не сверен).
- d'Afflisio E., Braca P., Willett P. (2021). Malicious AIS Spoofing and Abnormal Stealth Deviations. https://doi.org/10.1109/TAES.2021.3083466
- Oliva G., Mazzá B., Setola R. (2026). An Innovation-Based Approach to Detect Stealthy Disturbance Attacks. https://arxiv.org/abs/2604.17572
- Winkel J. et al. (2026). SeaSpoofFinder. https://arxiv.org/abs/2602.16257
- Park S., Cho D., Son P.-W. (2026). AIS-Based Maritime GNSS RFI Monitoring. https://arxiv.org/abs/2603.11055
- Raymaker A. et al. (2026). Measuring Large-Scale GPS Spoofing in Global Maritime Traffic. https://arxiv.org/abs/2609.37676
- Kontopoulos I. et al. (2018). Countering Real-Time Stream Poisoning. https://zenodo.org/records/3269682
- C4ADS (2019). Above Us Only Stars. https://c4ads.org/reports/above-us-only-stars/
- Wolsing K. et al. (2022). Anomaly Detection in Maritime AIS Tracks: A Review. https://doi.org/10.3390/jmse10010112
- Nguyen D. et al. (2021). GeoTrackNet. https://doi.org/10.1109/TITS.2021.3055614
- Maganaris C., Protopapadakis E., Doulamis N. (2024). Outlier detection in maritime environments. https://arxiv.org/abs/2406.09966
- Xie et al. (2025). AIS Data-Driven Maritime Monitoring Based on Transformer. https://arxiv.org/abs/2505.07374
- Kim S. et al. (2022). Towards a Rigorous Evaluation of Time-Series Anomaly Detection. https://doi.org/10.1609/aaai.v36i7.20680
- Tatbul N. et al. (2018). Precision and Recall for Time Series. https://arxiv.org/abs/1803.03639
- Huet A., Navarro J. M., Rossi D. (2022). Local Evaluation of Time Series Anomaly Detection Algorithms. https://arxiv.org/abs/2206.13167
- Wu R., Keogh E. (2021). Current Time Series Anomaly Detection Benchmarks are Flawed. https://doi.org/10.1109/TKDE.2021.3112126

## Второй прогон (2026-12-05): проверка ссылок и дополнения

Проверка выполнена вспомогательным агентом поиском в сети; данные проекта не передавались. Способ проверки:
«arXiv» — открыта страница аннотации; «текст» — открыт полный текст; «поиск» — только выдача поиска.

### Итог проверки

Все проверявшиеся работы существуют. Правки по существу:

- Winkel et al. 2026, SeaSpoofFinder (arXiv 2602.16257) — версия на arXiv отозвана автором (версия 2 без текста);
  для кинематической схемы опираться на Park et al. 2026 и Raymaker et al. 2026. Локальный PDF
  `docs/papers/SeaSpoofFinder – Potential GNSS Spoofing Event.pdf` по решению пользователя (2026-12-15)
  используется как источник мотивации VIP-16 (карты проблемных районов), а не как основной метод.
- Oliva, Mazzà, Setola 2026 (arXiv 2604.17572; принята в Control Engineering Practice): утверждение раздела 8
  «теоретический предел незаметного увода — около 200 м» неверно. Верно: в одном численном примере скрытая атака,
  проходящая тесты, дала отклонение до 209 м; атака вводится в состояние, а не в измерение. Работа проверяет не
  только NIS, но и смещение и временную независимость инноваций.
- arXiv 2605.30388 — Gocer, Bhuiyan, Hasan, Ahmad 2026, «A Novel Evaluation Metric for Unsupervised Learning in
  AIS-Based Maritime Anomaly Detection: MADQI»: работа о составном индексе оценки без разметки; изолирующий лес —
  пример, оконные признаки в аннотации не упомянуты.
- arXiv 2304.07420 — Sun, Darzi, Pan 2023: данные мобильных устройств, не суда.

Уточнения библиографии (содержание подтверждено):

| Работа | Уточнение | Способ |
| --- | --- | --- |
| arXiv 2601.20211 | Hütten M. 2026, Geomatics 6(1), 10, DOI 10.3390/geomatics6010010; порог 50 узлов — приложение A.1 | текст |
| arXiv 2610.01008 | Kasahara, Peters, Xu 2026; правило 1.3 номинальной скорости — приложение A.2; работа экономическая | текст |
| arXiv 1910.05424 | Watson, Woodill 2019; порог 32 км/ч как 99-й перцентиль | текст |
| Paulig, Okhrin 2024 | название оканчивается на «— the α-method»; отсечение 30 узлов — раздел 5.2 | текст |
| Park, Cho, Son 2026 | подтверждена | arXiv |
| Raymaker et al. 2026 | «She Spoofed Sea Ships by the Sea Shore: Measuring Large-Scale GPS Spoofing in Global Maritime Traffic», IEEE S&P 2027; пороги 5 км и 60 узлов подтверждены | текст |
| Li, Shi, Yu, Shi 2025 | подтверждена | arXiv |
| Mustaev et al. 2024 | примеры — аэростат и вход шаттла, не суда | arXiv |
| Xie et al. 2025 | IJCNN 2025, DOI 10.1109/IJCNN64981.2025.11228006 | arXiv |
| Duran-Martin et al. 2024 | ICML 2024 | arXiv |
| Maganaris et al. 2024 | PETRA '24, DOI 10.1145/3652037.3663916 | arXiv |
| Sensors 2016, 16(12), 2036 | Chen, Cui, Fu, Peng, Shan; DOI 10.3390/s16122036 | поиск |
| Nguyen, Fablet, TrAISformer | arXiv 2109.03958; IEEE Access 2024, DOI 10.1109/ACCESS.2024.3349957 | поиск |
| Yang et al. 2024 | вероятно: «Harnessing the power of machine learning for AIS data-driven maritime research», Transp. Res. Part E 183, 103426 — соответствие не подтверждено | поиск |
| Miller et al. 2018 | «Identifying Global Patterns of Transshipment Behavior», Front. Mar. Sci. 5:240; сегментация при нереальной скорости или разрыве больше 24 ч | текст |
| Патент US 8594927 | Thales, 2013, навигация по рельефу (не GNSS); счётчик отвергнутых измерений → «фильтр потерян» → фильтр сходимости | текст |
| Kujur, Khanafseh, Pervan 2024 | NAVIGATION, 2024; монитор требует ИНС; DOI не сверен | поиск |
| Tanıl et al. 2018 | IEEE TAES 54(1), 131–143, DOI 10.1109/TAES.2017.2739924 | поиск |
| Bar-Shalom, Li, Kirubarajan 2001 | Wiley, DOI 10.1002/0471221279 | поиск |
| Roth, Özkan, Gustafsson 2013 | ICASSP 2013, DOI 10.1109/ICASSP.2013.6638770 | поиск |
| Blom, Bar-Shalom 1988 | IEEE TAC 33(8), 780–783, DOI 10.1109/9.1299 | поиск |
| Särkkä 2013 | CUP, DOI 10.1017/CBO9781139344203 | текст |
| Page 1954 | Biometrika 41(1–2), 100–115 | поиск |
| Basseville, Nikiforov 1993 | Prentice Hall | поиск |
| Liu, Ting, Zhou 2008 | ICDM 2008, DOI 10.1109/ICDM.2008.17 | поиск |

### Новые работы 2025–2026

Рецензируемых работ точно под постановку (одно судно, только координаты) не найдено.

- Очистка траекторий: Garcez Duarte, Sakr 2025, «An experimental study of existing tools for outlier detection
  and cleaning in trajectories», GeoInformatica 29 (arXiv 2511.20139) — сравнение десяти библиотек, аннотация;
  Hütten 2025, Geomatics 5(4), 69 (arXiv 2511.23016) — аннотация; TrajCleaner 2026, Transp. Res. Part E 105131 —
  только сниппет. Причинных или потоковых методов очистки AIS не найдено.
- Подмена и глушение на одном приёмнике: Zelinka, Kost, Hrúz 2025 (arXiv 2510.19890) — вход псевдодальности, к
  постановке не применимо; Kriezis et al. 2025, ION ITM — только сниппет.
- Робастная фильтрация: Yang, Boyd 2025, «Iteratively Saturated Kalman Filtering» (arXiv 2507.00272) — аннотация.
  Работ по повторному захвату после длинной серии не найдено.
- Фильтр Калмана и бустинг по признакам инноваций: работ не найдено (поиск ограничен) — комбинация второго
  прогона является собственной конструкцией.
- Событийные метрики (препринты, аннотации): Wagner et al. 2025 (arXiv 2510.17562) — ни одна из 37 метрик не
  выполняет все формальные свойства; Jing et al. 2025, OIPR (arXiv 2503.01260) — поточечные метрики завышают
  детекторы длинных аномалий, событийные обманываются фрагментированными срабатываниями; Li et al. 2026, DQE
  (arXiv 2603.06131).

### Что это меняет

- Список методов к проверке (раздел 9) не меняется.
- Идеи, не реализованные во втором прогоне: тест временной независимости инноваций замороженного доверенного
  фильтра (Oliva et al.); эпизодная логика Raymaker et al. (доля аномальных точек в окне 30 минут, выход после
  120 чистых минут) — окно не укладывается в задержку 5 минут.
- Метрики: одной событийной метрики недостаточно — приводятся поточечные и событийные вместе.
