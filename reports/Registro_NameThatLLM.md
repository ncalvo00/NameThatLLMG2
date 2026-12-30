# Registro unificado de experimentos — Name That LLM

**Actualización:** 28/12/2026. Documento de seguimiento para el informe académico, no entrega definitiva.

## Contexto y protocolo

- Clasificación de 18 modelos de lenguaje a partir de 2.699 textos etiquetados correspondientes a 150 prompts.
- Métrica: balanced accuracy (media del recall por clase). Se usa validación agrupada por `prompt_id` para evitar compartir prompts entre entrenamiento y validación. En los experimentos comparables de cinco folds se usa StratifiedGroupKFold, semilla 42.
- Objetivo orientativo del equipo: 0,55–0,60; la V4 alcanza 0,5483 OOF (aproximadamente 0,55), con reservas sobre generalización a datos desbalanceados. Las cifras siguientes son validación local, no puntuaciones oficiales del leaderboard.
- Las configuraciones elegidas sobre los mismos folds y las mezclas ajustadas sobre una única partición pueden tener una estimación optimista.

## 1. Historial previo del compañero

Fuente: JSON originales presentes en `codigo_namethatllm.zip`, copia del repositorio de trabajo. Fechas exactas de cada ejecución no confirmadas.

| Experimento (5 folds) | Media | OOF | Fuente |
|---|---:|---:|---|
| TF-IDF char (1–5) + word (1–2) + LogReg | 0.3122 | 0.3123 | baseline_tfidf.json |
| tfidf+LinearSVC | 0.3348 | — | experiments_style.json |
| tfidf+style(w=0.1)+LinearSVC | 0.3819 | — | experiments_style.json |
| tfidf+style(w=0.3)+LinearSVC | 0.3593 | — | experiments_style.json |
| tfidf+SGD(modified_huber) | 0.2726 | — | experiments_style.json |
| style+LogReg | 0.2822 | — | experiments_style.json |
| style+HistGB | 0.2449 | — | experiments_style.json |
| blend(svc,0.7|histgb,0.3) | 0.3179 | — | experiments_style.json |
| blend(svc,0.5|histgb,0.5) | 0.2749 | — | experiments_style.json |
| tfidf_style_svc | 0.3819 | — | blend_embeddings.json |
| embeddings_logreg | 0.3627 | — | blend_embeddings.json |
| blend_w_emb=0.3 | 0.3960 | — | blend_embeddings.json |
| blend_w_emb=0.4 | 0.3871 | — | blend_embeddings.json |
| blend_w_emb=0.5 | 0.3774 | — | blend_embeddings.json |
| blend_w_emb=0.6 | 0.3730 | — | blend_embeddings.json |
| blend_w_emb=0.7 | 0.3693 | — | blend_embeddings.json |

La mejor media guardada en cinco folds del historial previo es **0,3960**, obtenida al combinar SVC + embeddings con peso 0,3 de embeddings. El valor se seleccionó comparando distintos pesos sobre las mismas predicciones de validación.

### Experimentos LoRA (un solo fold de 540 textos)

| Modelo/peso de LoRA | Balanced accuracy |
|---|---:|
| LoRA | 0.3852 |
| SVC | 0.3815 |
| Mezcla LoRA + SVC, peso 0.2 | 0.4352 |
| Mezcla LoRA + SVC, peso 0.3 | 0.4074 |
| Mezcla LoRA + SVC, peso 0.4 | 0.3944 |
| Mezcla LoRA + SVC, peso 0.5 | 0.3870 |
| Mezcla LoRA + SVC, peso 0.6 | 0.3907 |
| Mezcla LoRA + SVC, peso 0.7 | 0.3852 |
| Mezcla LoRA + SVC, peso 0.8 | 0.3852 |

Fuente: blend_lora.json. El mejor valor, **0,4352**, usa pesos escogidos sobre esa misma validación; no equivale a cinco folds ni a resultado oficial de Kaggle.

## 2. Nuevos experimentos (28/12/2026)

### V1A. Huellas de estilo ampliadas y SVM no lineal

- Hipótesis: añadir palabras funcionales, patrones morfológicos, signos, ritmo y límites del texto podría reducir dependencia del contenido temático.
- Ejecución realizada en el entorno de trabajo de ChatGPT (CPU, scikit-learn 1.8.0), 177,4 s, cinco folds.
- Código: `src/experiments_fingerprint.py`. Registro: `reports/experiments_fingerprint_seed42.json`.

| Variante | Media 5 folds | OOF |
|---|---:|---:|
| referencia_tfidf_estilo_svc | 0.3819 | 0.3819 |
| huella_lineal_C0.3 | 0.3704 | 0.3704 |
| kernel_mixto_C3 | 0.3689 | 0.3690 |
| kernel_mixto_C15 | 0.3689 | 0.3690 |
| huella_lineal_C1.0 | 0.3648 | 0.3649 |
| kernel_estilo_C3 | 0.3586 | 0.3586 |
| kernel_estilo_C15 | 0.3578 | 0.3579 |

**Conclusión:** las variantes ampliadas quedan por debajo de la referencia 0,3819. Se descartan como solución principal y se documentan como experimento fallido. No demuestra que todos los rasgos añadidos carezcan de utilidad.

### V1B. NB-SVM y mezcla con la referencia

- Hipótesis: ponderar los n-gramas por su asociación supervisada con cada clase puede aportar señales complementarias.
- Ejecución completa en el portátil de Roberto el 28/12/2026; tiempo total: 256,9 s. Fuente: salida de terminal aportada en el chat.
- Código: `src/experiments_nbsvm.py`. Registro generado en el portátil: `reports/experiments_nbsvm_seed42.json`.

| Variante | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Media | OOF |
|---|---:|---:|---:|---:|---:|---:|---:|
| Referencia TF-IDF + estilo + SVC | 0.3686 | 0.3852 | 0.4111 | 0.3574 | 0.3870 | 0.3819 | 0.3819 |
| NB-SVM C=0,3 | 0.3649 | 0.3796 | 0.3889 | 0.3407 | 0.3926 | 0.3734 | 0.3734 |
| Mezcla NB-SVM C=0,3 | 0.3761 | 0.3852 | 0.4056 | 0.3537 | 0.4019 | 0.3845 | 0.3845 |
| NB-SVM C=1,0 | 0.3593 | 0.3833 | 0.3852 | 0.3296 | 0.3963 | 0.3708 | 0.3708 |
| Mezcla NB-SVM C=1,0 | 0.3742 | 0.3926 | 0.4037 | 0.3519 | 0.3981 | 0.3841 | 0.3841 |

**Conclusión:** mejora marginal de +0,0026 (+0,26 puntos porcentuales) respecto al SVC de referencia, pero inferior a la mezcla previa con embeddings (0,3960). NB-SVM aislado empeora; no merece más ajuste por el momento.

### V1C. Clasificación jerárquica por familias (piloto)

- Hipótesis: identificar primero la familia y después el modelo específico podría facilitar la clasificación.
- Un solo fold de 539 textos, 15,4 s, entorno de trabajo CPU. No se efectuó validación completa.
- Código: `src/experiments_hierarchy.py`. Registro: `reports/experiments_hierarchy_seed42_quick.json`.

| Variante | Balanced accuracy (fold 1) |
|---|---:|
| refuerzo_familia_0.2 | 0.3688 |
| blend_jerarquico_0.4 | 0.3686 |
| referencia_tfidf_estilo_svc | 0.3686 |
| blend_jerarquico_0.6 | 0.3669 |
| blend_jerarquico_0.2 | 0.3649 |
| refuerzo_familia_0.4 | 0.3540 |
| refuerzo_familia_0.6 | 0.3485 |
| jerarquico | 0.3430 |

**Conclusión provisional:** no hay mejora significativa en el piloto; no puede concluirse su rendimiento en cinco folds.

### V2. Fine-tuning completo de DeBERTa-v3-base (piloto completado)

- Notebook: `notebooks/05_transformer_finetune.ipynb` (preparado en el chat y ejecutado por Roberto en Colab con GPU configurada).
- Propuesta: encoder completo con pooling CLS + media de tokens, cuatro épocas, mezcla prefijada de peso 0,7 encoder y 0,3 SVC.
- Validación: fold 0, 2.159 muestras de entrenamiento y 540 de validación. La referencia en este entorno fue 0,3815, distinta del fold de 539 textos usado en la prueba anterior. No comparar como si fueran exactamente las mismas muestras.
- Incidencias resueltas: detección de datos (carga explícita de train.csv), incompatibilidad Protobuf del tokenizer rápido (tokenizer lento) y error de backward con gradient checkpointing (configuración no reentrante).
- Duración registrada: 319,5 s (5 min 19,5 s) para esta ejecución; no incluye necesariamente todas las incidencias ni descargas anteriores.
- Fuente: salida de terminal y archivo `namethatllm_v2_resultados.zip` recibido el 28/12/2026. Contiene `transformer_v2_results.json` y las predicciones `predictions_fold0_best.npz` y `predictions_fold0_last.npz`. Carpeta propuesta en el repositorio: `reports/transformer_v2/`.
- Configuración confirmada por JSON: Tesla T4, scikit-learn 1.6.1, PyTorch 2.14.1+cu130, Transformers 4.57.6; longitud máxima 448 tokens, batch 8, acumulación 2, LR encoder 2e-5, LR cabeza 1e-4, semilla 42. SHA256 de train.csv coincide con los datos anteriores.

| Época | Pérdida train | Balanced accuracy encoder | Balanced accuracy mezcla |
|---|---:|---:|---:|
| 1 | 2,7340 | 0,1870 | 0,2889 |
| 2 | 2,1279 | 0,2519 | 0,2907 |
| 3 | 1,7463 | 0,2889 | 0,3130 |
| 4 | 1,5479 | 0,2963 | 0,3259 |

Referencia: **0,3815**. El mejor epoch exploratorio fue el cuarto; el encoder alcanzó 0,2963 y la combinación 0,3259, 0,0556 por debajo de la referencia (5,56 puntos porcentuales).

**Conclusión:** la pérdida de entrenamiento baja y la métrica de validación aumenta durante las cuatro épocas, pero la configuración completa no supera la referencia. No se puede determinar si más épocas mejorarían el resultado; por coste y rendimiento actual, se descarta el encoder aislado como solución principal. Posteriormente se entrenaron los cuatro folds restantes aprovechando sus predicciones para V3 y V4. El piloto por sí solo no es una validación OOF completa ni una puntuación de Kaggle.

### V3. Agrupación temática inferida + mezcla SVC/DeBERTa + asignación con penalización (piloto)

- Motivación: 149 de 150 prompts de train tienen 18 respuestas, una por modelo; el restante tiene 17. No se asume que el test esté equilibrado: la descripción oficial de Kaggle indica cantidades desiguales por clase y distribución pública/privada distinta (https://www.kaggle.com/competitions/name-that-llm/overview/rules).
- Método: agrupación jerárquica de textos por distancia coseno de TF-IDF word (1–2), sin mirar prompt_id de validación. El umbral 0,95 se seleccionó usando exclusivamente una muestra de 30 prompts de entrenamiento. Se penalizan repeticiones de clase al resolver asignación lineal conjunta, sin obligar a un ejemplar de cada modelo ni a un tamaño fijo de grupo. Mezcla 70% SVC / 30% DeBERTa, penalización 2; estos dos parámetros se seleccionaron exploratoriamente en el fold 0, no son una medida independiente.
- Fuente: NPZ del piloto V2, mismos 540 registros y clases, sin reentrenar. Código: `src/experiments_topic_assignment.py`. JSON: `reports/experiments_topic_assignment_predictions_fold0_last.json`.
- El diagnóstico de recuperación de grupos (solo medido después de inferirlos) dio F1 por pares 0,985. No se usan grupos reales de validación en clasificación.
- Para evitar depender del equilibrio ideal se simularon cuatro subconjuntos con tasas por clase desiguales; son pruebas de estrés, no test real. Mantener el protocolo fijado para los folds 1–4.

| Escenario | n | SVC | V3 |
|---|---:|---:|---:|
| Fold completo | 540 | 0,3815 | 0,5593 |
| Desbalance simulado 1 | 352 | 0,3592 | 0,4490 |
| Desbalance simulado 2 | 309 | 0,3813 | 0,4517 |
| Desbalance simulado 3 | 340 | 0,3884 | 0,4633 |
| Desbalance simulado 4 | 335 | 0,4108 | 0,4834 |
| Media escenarios desbalanceados | — | 0,3849 | 0,4618 |

**Conclusión provisional:** +0,1778 en el fold completo y +0,0769 de media en las pruebas de estrés. El resultado depende del agrupamiento y del grado de desbalance. No representa 5 folds ni el leaderboard. El uso de asignación rígida con cuotas iguales se descartó por riesgo de incompatibilidad con la estructura del test. Variantes exploratorias de rasgos relativos al grupo tampoco aportaron mejora clara sobre la combinación simple.

**Validación ampliada completada (28/12/2026):** Roberto ejecutó `notebooks/06_topic_assignment_validation.ipynb` en Colab. Fuente: `namethatllm_v3_resultados.zip`, que contiene predicciones y reportes de los folds 1–4, guardables en `reports/transformer_v3/`. Tiempo de ejecución GPU registrado: 1171,5 s (19 min 31,5 s). Se mantuvo la configuración V2 de encoder y los parámetros de V3. Se comprobaron IDs, etiquetas, ausencia de prompts compartidos entre train y validación y cobertura OOF única de las 2699 muestras.

### V4. Mezcla geométrica de probabilidades y validación OOF

- Hipótesis: combinar los scores en escala logarítmica permite aprovechar el acuerdo entre ambos modelos; la potencia 0,5 suaviza las probabilidades, modificando el peso efectivo de la penalización.
- Se reutilizaron los NPZ del último epoch de los cinco folds, sin reentrenar ni necesitar GPU adicional. Se compararon variantes de mezcla y penalización en el fold piloto 0, seleccionando por media entre la métrica del fold completo y la media de cuatro pruebas de estrés. Se fijó la mezcla geométrica con peso encoder 0,3, potencia 0,5 y penalización 2; después se calculó la métrica de los cuatro folds restantes. El desarrollo de V4 se realizó tras conocer las métricas de V3: no constituye una evaluación externa completamente ciega.
- Fórmula: P proporcional a (P_SVC^0,7 × P_DeBERTa^0,3)^0,5, normalizada por fila. Se preserva la inferencia de grupos y asignación blanda de V3.
- Código reproducible: `src/experiments_cv_final.py`. JSON: `reports/experiments_cv_final.json`. Ejecutado en el entorno CPU de ChatGPT, con comprobación de cobertura OOF, clases e IDs, y validación agrupada. Tiempo registrado: 3,6 s.

| Fold | n | SVC | Mezcla aritmética independiente | V3 | V4 |
|---|---:|---:|---:|---:|---:|
| 0 | 540 | 0.3815 | 0.4037 | 0.5593 | 0.5963 |
| 1 | 540 | 0.3667 | 0.4000 | 0.4759 | 0.4981 |
| 2 | 540 | 0.3815 | 0.3815 | 0.5204 | 0.5444 |
| 3 | 539 | 0.4020 | 0.3982 | 0.5672 | 0.5635 |
| 4 | 540 | 0.3704 | 0.3907 | 0.5167 | 0.5389 |
| OOF global | 2699 | 0.3804 | 0.3949 | 0.5279 | **0.5483** |
| Media folds 1–4 | 2159 | 0.3801 | 0.3926 | 0.5201 | **0.5362** |

| Pruebas de estrés (4 por fold) | SVC | Mezcla independiente | V3 | V4 |
|---|---:|---:|---:|---:|
| Media 20 escenarios | 0.3822 | 0.3949 | 0.4518 | **0.4672** |
| Media 16 escenarios folds 1–4 | 0.3815 | 0.3940 | 0.4493 | **0.4631** |

**Conclusión:** V4 mejora en 16,78 puntos porcentuales respecto al SVC de referencia en las mismas predicciones OOF (0,3804 → 0,5483), y en 2,04 puntos respecto a V3. En los cuatro folds distintos al piloto mejora de 0,5201 a 0,5362; V4 baja ligeramente frente a V3 en fold 3. En desbalance simulado, mejora de 0,3822 a 0,4672 respecto al SVC, pero el resultado es inferior al benchmark equilibrado. El valor 0,5483 redondea a 0,55; no supone un 0,60 ni una métrica oficial de Kaggle. V4 es la variante recomendada provisional para el informe; queda por preparar la inferencia final sobre test si se necesita.


**Reproducción local confirmada por Roberto:** ejecutó `python src/experiments_cv_final.py` el 28/12/2026 en el portátil, entorno `namethatllm`. Reprodujo exactamente el OOF 0,5482525478498634 y las métricas por fold y de estrés previamente registradas. El JSON quedó en `reports/experiments_cv_final.json`.

### V5. Embeddings Qwen congelados, centrado temático y ensemble final

- Ejecutado por Roberto en Colab (Tesla T4, 28/12/2026). Fuente: `namethatllm_v5_resultados.zip` (JSON de resultados, embeddings y predicciones OOF). Notebook: `notebooks/07_qwen_embeddings_v5.ipynb`; script: `src/experiments_embeddings_v5.py`. Reporte: `reports/transformer_v5/experiments_embeddings_v5.json`.
- Modelo: Qwen/Qwen2.5-1.5B base congelado, mean pooling de capas 14, 21 y 28 (1536 dimensiones por capa, 4608 concatenadas), longitud máxima 384, batch 8. Entrenamiento de dos regresiones logísticas C=0,02: embeddings originales y embeddings centrados restando la media del grupo multiplicada por n/(n+2), para suavizar grupos pequeños. Se emplean los prompts conocidos de entrenamiento para el centrado del train y los grupos inferidos por texto para validación; nunca los prompt_id de validación.
- Selección exploratoria en fold 0: modo promedio de las dos regresiones y peso adicional 0,2; criterio (balanced accuracy fold completo + media escenarios desbalanceados)/2. Otras opciones comparadas incluyen V4 sin cambios. Parámetros fijados para evaluar folds 1–4. Fórmula final: P proporcional a (P_SVC^0,56 × P_DeBERTa^0,24 × P_Qwen^0,20)^0,5, con P_Qwen = promedio aritmético de las probabilidades de ambas regresiones. Normalización por fila y asignación temática con penalización blanda de repetición 2.
- Tiempo de evaluación registrado: 476,2 s (7 min 56,2 s). El JSON indica 0,0 s de extracción, por lo que la duración original de la extracción Qwen no quedó registrada de manera fiable (posible reutilización de embeddings en reejecución). Versiones: scikit-learn 1.6.1, PyTorch 2.14.1+cu130, Transformers 4.57.6.
- Comprobación: SHA256 e IDs de los embeddings coinciden con train.csv; las etiquetas y las puntuaciones de los vectores OOF se recalcularon y coinciden exactamente con el reporte. El campo ids de v5_oof_predictions.npz se guardó como matriz de objetos; no se deserializó con pickle en la comprobación.

| Fold | n | Qwen original | Qwen centrado | V4 | V5 | Stress V4 | Stress V5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 540 | 0.3889 | 0.5241 | 0.5963 | 0.6556 | 0.4836 | 0.5735 |
| 1 | 540 | 0.3907 | 0.4870 | 0.4981 | 0.6407 | 0.4512 | 0.5380 |
| 2 | 540 | 0.3463 | 0.4870 | 0.5444 | 0.6315 | 0.4390 | 0.5427 |
| 3 | 539 | 0.3706 | 0.5322 | 0.5635 | 0.6840 | 0.4773 | 0.5831 |
| 4 | 540 | 0.3315 | 0.5056 | 0.5389 | 0.6278 | 0.4850 | 0.5536 |
| OOF global / media estrés | 2699 | 0.3656 | 0.5071 | 0.5483 | **0.6479** | 0.4672 | **0.5582** |
| Media folds 1–4 | 2159 | 0.3598 | 0.5030 | 0.5362 | **0.6460** | 0.4631 | **0.5544** |

**Conclusión:** objetivo orientativo 0,55–0,60 superado en validación local (OOF 0,6479). El incremento de V5 respecto a V4 es 0,0996 (+9,96 puntos porcentuales); mejora los cinco folds, así como el estrés sintético (+9,10 pp). La mejora frente a SVC de referencia en las mismas predicciones OOF es 0,2675 (+26,75 pp). El centrado temático aporta la mejora individual más destacada (0,3656 → 0,5071). La validación no es externa ciega: fold 0 se emplea para selección y las variantes se desarrollaron tras observar resultados previos. No se conoce balanced accuracy del test oculto. Dada la mejora y el objetivo alcanzado, se selecciona V5 para el notebook final sin realizar más ajuste de hiperparámetros.

### Solución definitiva: entrenamiento con todos los ejemplos e inferencia

Se ha preparado `notebooks/08_submission_final_v5.ipynb`, que vuelve a entrenar SVC y DeBERTa sobre los 2699 ejemplos, extrae embeddings congelados de Qwen para train y test, entrena las dos regresiones, aplica los parámetros fijos de V5 y genera `submission.parquet` en formato id/model. El notebook conserva la inferencia de grupos y no utiliza etiquetas de test. Ejecutado con éxito por Roberto en Kaggle el 28/12/2026, con GPU T4 e Internet habilitado durante la ejecución de desarrollo. Versión guardada mediante Quick Save con guardado de outputs, nombrada «V5 - Solucion final» (según confirmación del usuario). Notebook: https://www.kaggle.com/code/robertocanrubio/notebookcdadb37505. La modalidad offline exige los modelos base y dependencias disponibles localmente y aún no se ha verificado.

**Evidencia de ejecución final:** `reports/final_v5/namethatllm_final_summary.json`. Entorno: Tesla T4, PyTorch 2.11.0+cu130, Transformers 4.57.6, scikit-learn 1.6.1. Umbral temático sobre los datos completos de entrenamiento: 0,96. Se infirieron dos grupos en los tres textos de test visible.

| Fase | Tiempo (s) |
|---|---:|
| Modelo clásico | 15,5 |
| DeBERTa (4 épocas) | 312,1 |
| Embeddings Qwen (2702 textos, 4608 dimensiones) | 107,8 |
| Regresiones logísticas | 41,9 |
| Total (incluye otras operaciones) | 616,9 |

| Época | Pérdida de entrenamiento |
|---|---:|
| 1 | 2,6923 |
| 2 | 2,0361 |
| 3 | 1,6827 |
| 4 | 1,4891 |

Se verificó localmente que SHA256 de train.csv y test.csv coinciden con el resumen, que SHA256 del parquet coincide con el resumen, y que contiene exactamente las columnas id/model, los tres IDs esperados (sin duplicados) y etiquetas válidas. Las advertencias de dependencias y obsolescencia no impidieron completar la ejecución. La descarga automática intentó ejecutarse en Kaggle y produjo un error JavaScript después de escribir ambos archivos; se corrigió la condición final a `if COLAB and not KAGGLE:` y Roberto ejecutó únicamente la última celda sin error. Esta corrección no cambia los modelos ni la métrica.

**Limitación:** el test visible comprende solo tres ejemplos, por lo que constata el funcionamiento y el formato, no el rendimiento en el test oculto. No se realizó envío oficial a la competición ni se obtuvo su métrica.

## 3. Estado y siguientes pasos

- Mejor media previa de cinco folds: **0,3960** (SVC + embeddings, historial del compañero; selección de pesos en los folds). Mejor resultado actual: **V5 0,6479 OOF** (2699 ejemplos), media de folds 1–4 0,6460 y estrés desbalanceado 0,5582.
- V4 reproducida exactamente por Roberto en portátil; V5 ejecutada con éxito en Colab y resultados verificados.
- Para reproducir las métricas de V5: conservar los NPZ de fold 0 en reports/transformer_v2/ y folds 1–4 en reports/transformer_v3/, extraer el ZIP de resultados V5 en reports/transformer_v5/ y ejecutar `python src/experiments_embeddings_v5.py --embeddings reports/transformer_v5/train_embeddings_v5.npz`.
- Notebook final V5 ejecutado correctamente en Kaggle y archivos verificados. Próximos pasos: consolidar GitHub con el compañero (sin publicar datos ni pesos ni predicciones/embeddings); redactar informe UNE y materiales para la presentación. Confirmar fechas de experimentos previos, horas y reparto real de trabajo. No se cuenta con una métrica oficial de Kaggle.

## 4. Instrucciones de mantenimiento

Cada experimento nuevo añadirá fecha, responsable/entorno, hipótesis, cambios respecto a la referencia, parámetros, nombre del archivo, número de folds, métricas, tiempo, conclusión y decisión. No se inventarán datos, resultados, fechas ni aportaciones. Para incorporar cambios a GitHub, conservar los scripts y los JSON originales en el repositorio y añadir este registro en reports/ cuando el equipo lo desee.
