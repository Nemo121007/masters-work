# Обозначения #

$$ P=\{(t_i,\mathrm{lat}_i,\mathrm{lon}_i,\hat l_i)\}_{i=1}^{N}, \qquad G=\{(t_i,\mathrm{lat}_i,\mathrm{lon}_i,l_i)\}_{i=1}^{N}. $$

$P$ — предсказание, $G$ — эталонная разметка; $l_i,\hat l_i\in\{\mathrm{move},\mathrm{anomaly}\}$. Положительный класс — аномалия:

$$ a_i=\mathbf1[l_i=\mathrm{anomaly}], \qquad \hat a_i=\mathbf1[\hat l_i=\mathrm{anomaly}]. $$

Точка без оценки (модель не дала оценку аномальности) не входит в метрики классификации; в заполненной траектории предсказания она восстанавливается, как отвергнутая.

Заполнение траекторий: в аномальных точках $G$ (и в отвергнутых и не оценённых точках $P$) координаты восстанавливаются линейной интерполяцией по времени между ближайшими штатными соседями в плоскости ENU:

$$ x^*=x_l+\alpha(x_r-x_l),\qquad y^*=y_l+\alpha(y_r-y_l),\qquad \alpha=\frac{t_i-t_l}{t_r-t_l}. $$

Точки вне отрезка между первой и последней точками штатного хода сохраняют исходные координаты. Заполненные траектории задаются в плоскости ENU с началом координат в первой точке $G$; все расстояния и длины в геопространственных метриках — евклидовы по $x$, $y$, в метрах:

$$ d_i=\sqrt{(x^G_i-x^P_i)^2+(y^G_i-y^P_i)^2}. $$

Метрики считаются по готовой паре $(P,G)$. Основной набор метрик сравнения моделей — MCC, временная близость (допуск по времени) и покрытие; остальные метрики — справочные, используются по явному указанию (решение 2026-12-15). Временной аспект интерпретирует временная близость.

# MCC #

**Коэффициент корреляции Мэттьюса** (Matthews correlation coefficient, MCC) — коэффициент корреляции Пирсона между двумя бинарными векторами: эталонной разметкой и предсказанием (каждая компонента кодируется как 0 или 1). Эквивалентно он выражается через четыре числа таблицы сопряжённости $TP$, $FP$, $FN$, $TN$ и принимает значения от $-1$ до $1$.

Считается **по точкам с оценкой** (point-wise); положительный класс — **аномалия**. В экспериментах MCC — главный критерий выбора порога $\tau$ (и гиперпараметров вроде $\varepsilon$, $k$) на обучающей выборке и метрика итоговых таблиц на тестовой выборке.

Применяется в бинарной классификации, в том числе при сильном дисбалансе классов, когда accuracy и доля «большого» класса малоинформативны. Метрика одновременно учитывает все четыре ячейки таблицы сопряжённости и симметрично отражает цену ложных срабатываний и пропусков; тривиальные предсказания «всегда аномалия» или «всегда штатный ход» обычно дают MCC около нуля, даже если accuracy высока.

$$
\mathrm{MCC}=\frac{TP\cdot TN - FP\cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}},
$$

$$
TP=\sum_i\mathbf1[a_i=1\land\hat a_i=1], \quad FP=\sum_i\mathbf1[a_i=0\land\hat a_i=1], \quad FN=\sum_i\mathbf1[a_i=1\land\hat a_i=0], \quad TN=\sum_i\mathbf1[a_i=0\land\hat a_i=0].
$$

**Интерпретация:** $\mathrm{MCC}\in[-1,1]$; $1$ — полное совпадение масок; $0$ — согласие на уровне случайного предсказания при тех же маргинальных долях классов; отрицательные значения — систематическое расхождение хуже случайного. Если знаменатель равен нулю (в выборке или в предсказании только один класс), MCC в строгом смысле не определён; в расчётах принимается $0$.

**Источник:**

Chicco D., Jurman G. *The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation* // BMC Genomics. 2020. Vol. 21. Art. 6. DOI: [10.1186/s12864-019-6413-7](https://link.springer.com/article/10.1186/s12864-019-6413-7).

# Point-wise F1 #

Баланс полноты и точности бинарной классификации точек с оценкой. Время и координаты в расчёт не входят.

$$ \mathrm{Precision}=\frac{TP}{TP+FP}, \qquad \mathrm{Recall}=\frac{TP}{TP+FN}, \qquad F_1=\frac{2TP}{2TP+FP+FN}. $$

$$ TP=\sum_i\mathbf1[a_i=1\land\hat a_i=1], \quad FP=\sum_i\mathbf1[a_i=0\land\hat a_i=1], \quad FN=\sum_i\mathbf1[a_i=1\land\hat a_i=0]. $$

При нулевом знаменателе соответствующая доля не определяется. $F_1$ не определяется только при $TP=FP=FN=0$; при $TP=0$ и $FP+FN>0$ значение $F_1$ равно $0$.

**Источники**:

1. Powers D. M. W. *Evaluation: From Precision, Recall and F-Measure to ROC, Informedness, Markedness & Correlation* // Journal of Machine Learning Technologies. 2011. Vol. 2, No. 1. P. 37–63. DOI: [10.9735/2229-3981.2.1.37](https://doi.org/10.9735/2229-3981.2.1.37).
2. Schmidl S., Wenig P., Papenbrock T. *Anomaly Detection in Time Series: A Comprehensive Evaluation* // Proceedings of the VLDB Endowment. 2022. Vol. 15, No. 9. P. 1779–1797. DOI: [10.14778/3538598.3538602](https://doi.org/10.14778/3538598.3538602).
3. Sørbø S., Ruocco M. *Navigating the Metric Maze: A Taxonomy of Evaluation Metrics for Anomaly Detection in Time Series* // Data Mining and Knowledge Discovery. 2024. Vol. 38. P. 1027–1068. DOI: [10.1007/s10618-023-00988-8](https://doi.org/10.1007/s10618-023-00988-8).

# PR-AUC #

*В блокноте не считается (пункт плана).*

Площадь под кривой Precision–Recall по непрерывной оценке аномальности $s_i$: большее значение означает более аномальную точку. Бинарной разметки $\hat l_i$ недостаточно.

Для порога $\tau$, $\hat a_i(\tau)=\mathbf1[s_i\ge\tau]$:

$$ \mathrm{Precision}(\tau)=\frac{TP(\tau)}{TP(\tau)+FP(\tau)}, \qquad \mathrm{Recall}(\tau)=\frac{TP(\tau)}{TP(\tau)+FN(\tau)}, $$

$$ PR\text{-}AUC=\int_0^1\mathrm{Precision}(r)\,dr. $$

Узлы кривой — различные значения $s_i$ по убыванию; кривая дополняется точкой $(0,1)$, интеграл считается трапециями. Это площадь под PR-кривой, не average precision. Если в $G$ нет аномалий или score не задан, $PR\text{-}AUC$ не определяется.

**Источники**:

1. Saito T., Rehmsmeier M. *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets* // PLOS ONE. 2015. Vol. 10, No. 3. Article e0118432. DOI: [10.1371/journal.pone.0118432](https://doi.org/10.1371/journal.pone.0118432).
2. Schmidl S., Wenig P., Papenbrock T. *Anomaly Detection in Time Series: A Comprehensive Evaluation* // Proceedings of the VLDB Endowment. 2022. Vol. 15, No. 9. P. 1779–1797. DOI: [10.14778/3538598.3538602](https://doi.org/10.14778/3538598.3538602).
3. Sørbø S., Ruocco M. *Navigating the Metric Maze: A Taxonomy of Evaluation Metrics for Anomaly Detection in Time Series* // Data Mining and Knowledge Discovery. 2024. Vol. 38. P. 1027–1068. DOI: [10.1007/s10618-023-00988-8](https://doi.org/10.1007/s10618-023-00988-8).

# Affiliation F1 #

*В блокноте не считается (пункт плана).*

Event-level метрика Huet et al. Сравниваются истинные и предсказанные аномальные интервалы по времени. Географическое расстояние не используется.

Ось времени делится на зоны $I_j$: каждый момент относится к ближайшему истинному событию $gt_j$, $j=1,\ldots,m$. Граница между $I_j$ и $I_{j+1}$ — середина паузы между соседними истинными интервалами; у краёв ряда зона тянется до $t_0$ и $t_N$ (правая граница ряда — с последним шагом дискретизации, как у событий). Ширина $|I_j|$ задаёт масштаб штрафа в локальных $p_j$, $r_j$. Пусть $pred$ — объединение предсказанных аномальных интервалов, обрезанных по $I_j$. На зоне считаются средние направленные расстояния по времени:

$$ D^{\mathrm{prec}}_j=\mathrm{dist}(pred\cap I_j,\ gt_j), \qquad D^{\mathrm{rec}}_j=\mathrm{dist}(gt_j,\ pred\cap I_j). $$

Расстояние переводится в вероятность сравнением с равномерной случайной точкой в той же зоне. Precision усредняется только по событиям $S$, к которым попало хотя бы одно предсказание. Recall усредняется по всем $m$ истинным событиям:

$$ \mathrm{Precision}=\frac{1}{|S|}\sum_{j\in S}p_j, \qquad \mathrm{Recall}=\frac{1}{m}\sum_{j=1}^{m}r_j, $$

$$ F_1=2\frac{\mathrm{Precision}\cdot\mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}}. $$

При $S=\emptyset$ precision и $F_1$ не определяются. Если истинных событий нет, не определяются все три величины. Усреднение precision и recall по одному и тому же $m$ этой метрике не соответствует.

Поскольку $t_i$ у $P$ и $G$ совпадают, непрерывный участок $\{i:l_i=\mathrm{anomaly}\}$ становится полуинтервалом $[t_{\mathrm{start}},t_{\mathrm{end}+1})$. Если участок упирается в конец ряда, правая граница продолжается на последний шаг дискретизации.

**Источник**:
Huet A., Navarro J. M., Rossi D. *Local Evaluation of Time Series Anomaly Detection Algorithms* // Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD ’22). Washington, DC, USA, 2022. P. 3873–3883. DOI: [10.1145/3534678.3539339](https://doi.org/10.1145/3534678.3539339).

# Временная близость #

Основная метрика временного обнаружения: предсказание засчитывается эпизоду, если оно попадает в его окно допуска $[t-\Delta,\ t+\Delta]$. $\Delta$ задаётся вручную, одинаково для всех моделей и не подбирается по тестовой выборке; по умолчанию $\Delta=30$ с (3 шага ряда по 10 с).

Истинные эпизоды $m=1,\ldots,M$ — максимальные непрерывные участки $[b_m,e_m]$ с $l_i=1$, их временные отрезки $[t_{b_m},t_{e_m}]$. Предсказанные аномальные участки $k=1,\ldots,K$ — максимальные непрерывные участки точек с оценкой и $\hat l_i=1$, их временные отрезки $[t_{s_k},t_{f_k}]$; точка без оценки разрывает предсказанный участок. Окно допуска эпизода $m$:

$$ W_m=\bigl[\max(t_0,\ t_{b_m}-\Delta),\ \min(t_{N-1},\ t_{e_m}+\Delta)\bigr]. $$

Пара «эпизод — предсказанный участок» $(m,k)$ допустима, если отрезки пересекаются: $[t_{s_k},t_{f_k}]\cap W_m\neq\varnothing$. Выбирается взаимно однозначное сопоставление $\mathcal M$ допустимых пар с максимальным числом пар; при равенстве числа пар — с минимальной суммой расстояний до истинных эпизодов

$$ d_{mk}=\max\bigl(0,\ t_{b_m}-t_{f_k},\ t_{s_k}-t_{e_m}\bigr), $$

то есть расстояние равно нулю при пересечении с самим эпизодом и не превосходит $\Delta$ в пределах окна. Остальные пары не считаются.

$$ \mathrm{Precision}_\Delta=\frac{|\mathcal M|}{K},\qquad \mathrm{Recall}_\Delta=\frac{|\mathcal M|}{M},\qquad F_{1,\Delta}=2\frac{\mathrm{Precision}_\Delta\cdot\mathrm{Recall}_\Delta}{\mathrm{Precision}_\Delta+\mathrm{Recall}_\Delta}. $$

Краевые случаи: $\Delta=0$ допустимо (окно совпадает с эпизодом); окна обрезаются по первой и последней точке выборки; при $K=0$ и $M>0$ precision не определена, recall равен $0$, $F_{1,\Delta}=0$; при $M=0$ и $K>0$ recall не определена, precision равна $0$, $F_{1,\Delta}=0$; при $K=M=0$ все три величины не определены; если $\mathrm{Precision}_\Delta=\mathrm{Recall}_\Delta=0$, то $F_{1,\Delta}=0$. В основной таблице показывается $F_{1,\Delta}$; precision и recall выводятся при разборе по явному указанию.

# Detection Delay #

*Вспомогательная метрика (вне основного набора, по явному указанию).*

Задержка от начала истинного эпизода до первой детекции внутри него. NAB (Lavin, Ahmad) эту величину не определяет: там раннее обнаружение входит в гладкий score внутри anomaly window. Ниже — отдельное определение для этого benchmark.

Для эпизода аномалии — непрерывного интервала $S_k=\{i:l_i=\mathrm{anomaly}\}$:

$$ t_k^{\mathrm{start}}=\min_{i\in S_k}t_i, \qquad t_k^{\mathrm{detect}}=\min\{t_i:i\in S_k,\ \hat a_i=1\}, $$

$$ \mathrm{Delay}_k=t_k^{\mathrm{detect}}-t_k^{\mathrm{start}}. $$

Если внутри $S_k$ аномалия не предсказана ($\hat a_i=0$ на всём участке), событие undetected; положим $\mathrm{Delay}_k=t_k^{\mathrm{end}+1}-t_k^{\mathrm{start}}$, где $t_k^{\mathrm{end}+1}$ — время первой точки после эпизода (у эпизода в конце ряда — время последней точки, то есть длительность), чтобы пропуск был хуже любого обнаружения, в том числе у эпизода из одной точки. Нулевой задержкой пропуск не заменяется.

Среднее, медиана, 95-й перцентиль и максимум считаются по всем эпизодам аномалии, включая своевременные ($\mathrm{Delay}_k=0$). Дополнительно: $N_{\mathrm{on\,time}}$ — число эпизодов с $\mathrm{Delay}_k=0$ при детекции; $N_{\mathrm{late\,or\,missed}}$ — число опозданий и пропусков. Если истинных эпизодов нет, агрегаты задержки не определяются.

**Источники**:
1. Lavin A., Ahmad S. *Evaluating Real-Time Anomaly Detection Algorithms – The Numenta Anomaly Benchmark* // 2015 IEEE 14th International Conference on Machine Learning and Applications (ICMLA). 2015. P. 38–44. DOI: [10.1109/ICMLA.2015.141](https://doi.org/10.1109/ICMLA.2015.141).
2. Scharwächter E., Müller E. *Statistical Evaluation of Anomaly Detectors for Sequences* // Proceedings of the 6th ACM SIGKDD International Workshop on Mining and Learning from Time Series (KDD MiLeTS 2020). 2020. arXiv: [2008.05788](https://arxiv.org/abs/2008.05788). DOI: [10.48550/arXiv.2008.05788](https://doi.org/10.48550/arXiv.2008.05788). 

# RMSE (заполненные траектории) #

Для каждого индекса $i$ считается отклонение $d_i$ между заполненными траекториями $G$ и $P$ в плоскости ENU (см. «Обозначения»). RMSE считается по всем $n$ точкам выборки:

$$ RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n} d_i^2}. $$

Точки с $d_i = 0$ (совпадение заполненных координат) входят в сумму и знаменатель: знаменатель один для всех моделей, и RMSE сравнимо между ними. Если выборка пуста, $RMSE$ не определяется. $d_i$ и $RMSE$ — в **метрах**.

*Справочно (литература, в `GeospatialMetrics` не считается):* корень из среднего квадрата отклонения пропущенной аномалии от звена штатного хода по $S_{FN}=\{i:a_i=1\land\hat a_i=0\}$ и $V=\{i:\text{есть оба штатных соседа}\}$.

**Источники**:
1. Sturm J., Engelhard N., Endres F., Burgard W., Cremers D. *A Benchmark for the Evaluation of RGB-D SLAM Systems* // 2012 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS). 2012. P. 573–580. DOI: [10.1109/IROS.2012.6385773](https://doi.org/10.1109/IROS.2012.6385773).
2. Sørbø S., Ruocco M. *Navigating the Metric Maze: A Taxonomy of Evaluation Metrics for Anomaly Detection in Time Series* // Data Mining and Knowledge Discovery. 2024. Vol. 38. P. 1027–1068. DOI: [10.1007/s10618-023-00988-8](https://doi.org/10.1007/s10618-023-00988-8).

# Hausdorff Distance #

*В блокноте не считается; вместо него — $\max_i d_i$ по всем точкам заполненных траекторий (Max$(d_i)$ в итоговых таблицах).*

По пропускам $S_{FN}\cap V$ (см. справку в разделе RMSE):

$$ H_{FN}=\max_{i\in S_{FN}\cap V}d_i. $$

При пустом $S_{FN}$ значение равно $0$. Если $S_{FN}\cap V=\emptyset$ при непустом $S_{FN}$, $H_{FN}$ не определяется. $\max_i d_i$ — в **метрах**.

Это направленный максимум ошибки пропуска. Симметричное расстояние множеств $H(A,B)=\max\{h(A,B),h(B,A)\}$, $h(A,B)=\max_{a\in A}\min_{b\in B}d(a,b)$, здесь не считается: оно не использует ни время, ни маску пропуска.

**Источники**:
1. Olesen K. V., Boubekki A., Kampffmeyer M. C., Jenssen R., Christensen A. N., Hørlück S., Clemmensen L. H. *A Contextually Supported Abnormality Detector for Maritime Trajectories* // Journal of Marine Science and Engineering. 2023. Vol. 11, No. 11. Article 2085. DOI: [10.3390/jmse11112085](https://doi.org/10.3390/jmse11112085).
2. Yu C., Jiang Z., Zhang X., He W., Zhong C. *A Novel Trajectory Repairing Model Based on the Artificial Potential Field-Enhanced A\* Algorithm for Small Coastal Vessels* // Journal of Marine Science and Engineering. 2025. Vol. 13, No. 7. Article 1200. DOI: [10.3390/jmse13071200](https://doi.org/10.3390/jmse13071200).
# Distance Loss #

Ошибка длины траектории (distance loss, DL). У Yu et al. это модуль разности полных длин двух траекторий. Здесь длина — сумма евклидовых звеньев ломаной в плоскости ENU:

$$ L(T)=\sum_i\lVert\mathbf p_{i+1}-\mathbf p_i\rVert, \qquad \mathbf p_i=(x_i,y_i), \qquad DL=|L_{\mathrm{pred}}-L_{\mathrm{ref}}|. $$

На тестовой выборке $L_{\mathrm{ref}}$ и $L_{\mathrm{pred}}$ — длины заполненных траекторий $G$ и $P$ (см. «Обозначения»). Краевой аномальный участок без пары штатных соседей сохраняет исходные координаты.

Операционная ошибка длины — критерий выбора порога на обучающей выборке: $L_{\mathrm{pred}}$ — длина ломаной только по точкам, принятым за штатный ход, без интерполяции; соседние принятые точки соединяются напрямую.

Петля среди точек, принятых за штатные, увеличивает $L_{\mathrm{pred}}$ относительно $L_{\mathrm{ref}}$. $DL$ и длины $L$ — в **метрах**. Отношение $DL/L_{\mathrm{ref}}$ в итоговых таблицах не используется.

**Источник**:

Yu C., Jiang Z., Zhang X., He W., Zhong C. *A Novel Trajectory Repairing Model Based on the Artificial Potential Field-Enhanced A\* Algorithm for Small Coastal Vessels* // Journal of Marine Science and Engineering. 2025. Vol. 13, No. 7. Article 1200. DOI: [10.3390/jmse13071200](https://doi.org/10.3390/jmse13071200).
