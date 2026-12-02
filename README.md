# Конформное предсказание + количественный анализ Grad-CAM для триажа пневмонии

ResNet-18 (transfer learning) на датасете Chest X-Ray Images (Pneumonia, Kermany et al., N = 5856) объединяет **сплит-конформное предсказание** (статистическая неопределённость) с **количественной геометрией карт Grad-CAM** (анатомическая неопределённость). Ключевой вывод: при сомнениях модели внимание не «размывается», а **сжимается и угасает** — и это не артефакт утечки пациентов.

## Ключевые результаты и их источники

| Результат | Значение | Файл-источник |
|---|---|---|
| Квантиль q̂ (α = 0,10) | 0,7971 (порог 0,2029) | `week2/test_conformal_results.csv` (пересчёт из `week1/predictions.csv` в `week2/02_01_conform_prob.ipynb`) |
| Маргинальное покрытие | 91,58% (805/879) | `week2/test_conformal_results.csv`: колонки `in_set_*` × `true_label` |
| Средний размер \|C(X)\| | 1,4312 | `week2/test_conformal_results.csv`: колонка `set_size` |
| Состав множеств 1/2/3 | 524 / 331 / 24 | `week2/test_conformal_results.csv`: колонка `set_size` |
| Покрытие по классам (норма/бак./вир.) | 96,64% / 90,65% / 87,95% | `week4/statistical_summary_week4.json` → `coverage_audit.original_conformal_calibration` |
| Падение S_CAM (τ = 0,2) | 0,5784 → 0,4698 (−18,77%, p = 3,09×10⁻¹⁷) | `week3/statistical_summary_week3.json` → `attention_area_threshold_02`; сырые значения — `week3/test_conformal_xai_metrics.csv` (колонка `attention_area_02`) |
| Падение S_CAM (τ = 0,5) | 0,2693 → 0,2185 (−18,85%, p = 4,51×10⁻¹²) | `week3/statistical_summary_week3.json` → `attention_area_threshold_05`; колонка `attention_area_05` |
| Падение энтропии H | 3,3510 → 3,1220 натах (−6,83%, p = 1,01×10⁻¹⁸) | `week3/statistical_summary_week3.json` → `spatial_entropy`; колонка `spatial_entropy` |
| Корреляции ρ(S_CAM,\|C\|), ρ(H,\|C\|) | −0,3053; −0,3187 | `week3/statistical_summary_week3.json` → блоки корреляций |
| Механизм: ρ(S_CAM, p_true), ρ(H, p_true) | +0,5584; +0,5731 | `week3/statistical_summary_week3.json` → анализ механизма эффекта |
| Внутриклассовые падения (норма/бак./вир.) | −41,6% / −17,6% / −25,3% | `week3/statistical_summary_week3.json` → внутриклассовый анализ |
| Пересечение пациентов | 230 (калибровка 930, тест 759) | `week4/statistical_summary_week4.json` → `patient_leakage_audit` |
| Patient-disjoint перекалибровка | q̂ = 0,7971, покрытие 91,58% | `week4/statistical_summary_week4.json` → `patient_leakage_audit.patient_disjoint_calibration` |
| Кластерный бутстреп (B = 2000) | Δ = −0,1089, ДИ [−0,1354; −0,0829] | `week4/statistical_summary_week4.json` → `cluster_bootstrap_by_patient` |
| Ошибка синглтонов | 11,83% (62 из 524) | `week4/statistical_summary_week4.json` → `clinical_triage_decision_audit` |
| Рисунки 1–5 | — | `week3/figure1–4_*.png`, `week4/figure5_patient_robustness_week4.png` |

Цифры статьи синхронизированы с этими файлами: `article_final.docx`.

## Пайплайн запуска

Блокноты исполняются по порядку; рабочая директория каждого — **его собственная папка** (пути `../weekX/...`). GPU нужен только для этапов 2–3 (обучение и Grad-CAM); недели 3–4 считаются на CPU за минуты.

| Шаг | Блокнот | Продукт |
|---|---|---|
| 1 | `week1/01_01_dataset_formation.ipynb` | сплиты (1171 калибровка / 879 тест), фикс. сиды |
| 2 | `week1/01_02_model_training.ipynb` | `week1/best_model.safetensors` |
| 3 | `week1/01_03_predictions.ipynb` | `week1/predictions.csv` (вероятности по сплитам) |
| 4 | `week2/02_01_conform_prob.ipynb` | `week2/test_conformal_results.csv` (канонический LAC-квантиль) |
| 5 | `week2/02_02_grad_cam_maps_generation.ipynb` | `week2/outputs/gradcam/arrays` (1271 карта 224×224) + `visualizations` |
| 6 | `week3/03_01_build_test_conformal_xai_metrics.ipynb` | `week3/test_conformal_xai_metrics.csv` (метрики на нативной сетке 7×7) |
| 7 | `week3/03_02_statistical_analysis.ipynb` | `week3/statistical_summary_week3.json`, figure 1–4 |
| 8 | `week4/04_01_robustness_and_patient_leakage.ipynb` | `week4/statistical_summary_week4.json`, figure 5 |

Зависимости: `local_colab_dependencies.ipynb` (или `pip install numpy pandas scipy seaborn matplotlib pillow opencv-python torch torchvision pytorch-grad-cam safetensors tqdm`).

## Методологические заметки

- **Канонический LAC-квантиль**: k-я порядковая статистика скоров, k = ⌈(n+1)(1−α)⌉ (не `np.quantile(level = k/n, method='higher')` — тот даёт (k+1)-ю).
- **Метрики Grad-CAM — на нативной сетке 7×7** (49 ячеек): сохранённые 224×224 — точный билинейный ресемплинг (`cv2.INTER_LINEAR`) нормированной 7×7 внутри pytorch-grad-cam; нативная карта восстанавливается обращением матрицы растяжения (остаток ~1e-7, см. `test/01_01_gradcam_resize_roundtrip.ipynb`).
- **Верификация round-trip** (`test/01_01_gradcam_resize_roundtrip.ipynb`, T1–T6): ресемплинг 7→224 линеен и точно обращается; все 1271 карты лежат в столбцовом пространстве оператора растяжения; метрики инвариантны к аффинной нормировке библиотеки (float64 — точно, float32 — шум ≤ 1.2e-6); end-to-end из сырого снимка датасета воспроизводится сохранённая карта week2 (отклонение 6e-6 = float32 CPU/GPU), метрики восстановленной native совпадают с истинными (9e-10) и с week3 CSV.
- **Энтропия — в натах** (−Σ p ln p, максимум ln 49 ≈ 3,8918); S_CAM(τ) — доля ячеек из 49 с активацией ≥ τ.
- **Аудит утечки** (`week4`): JSON разделяет значения исходной калибровки (в статье) и patient-disjoint перекалибровки (аудит).

## Структура

```
week1/  датасет, обучение, предсказания      week3/  метрики XAI + статистика
week2/  конформный предиктор + Grad-CAM      week4/  робастность и триаж
test/   верификация пайплайна                article_final.docx
```
