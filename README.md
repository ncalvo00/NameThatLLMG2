# Name That LLM — Kaggle

Repositorio de trabajo del equipo para la competición [Name That LLM](https://www.kaggle.com/competitions/name-that-llm).

## Reto

Clasificar cada pasaje de texto por el modelo que lo generó (18 etiquetas). La métrica oficial es balanced accuracy: promedio del recall por clase. El train contiene 2.699 pasajes y 150 `prompt_id`; el test oculto contiene aproximadamente 4.000 pasajes cuyos prompts no aparecen en train.

## Validación

Separar los datos por `prompt_id` con `GroupKFold` o `StratifiedGroupKFold`. No usar una partición aleatoria por filas: mezclaría respuestas al mismo prompt entre train y validación y sobrestimaría el rendimiento esperado en prompts no vistos. Registrar siempre la media por fold y el balanced accuracy OOF.

## Entrega Kaggle

La entrega es un notebook de Kaggle que lee `test.csv` desde `/kaggle/input/competitions/name-that-llm/` y escribe `submission.parquet` con las columnas `id` y `model`. El notebook debe ejecutarse sin Internet y en menos de 9 horas.

## Estructura de trabajo sugerida

- `notebooks/`: EDA, validación y notebook final de submission.
- `src/`: preprocesado, features y modelos reutilizables.
- `reports/`: resultados de validación y notas de experimentos.
- `data/`: datos locales de Kaggle; no versionar ni subirlos.

## Puesta en marcha

1. Aceptar individualmente las reglas y unirse al equipo en Kaggle.
2. Descargar los datos desde Kaggle y guardarlos en `data/` (fuera de Git).
3. Crear un entorno Python e instalar las dependencias que se definan en `requirements.txt`.
4. Ejecutar validación agrupada por prompt antes de comparar experimentos.
5. Exportar y comprobar `submission.parquet` en un notebook de Kaggle con Internet desactivado.

## Fechas

- Inicio: 14 de octubre de 2026.
- Inscripción y fusiones de equipo: hasta el 6 de enero de 2027, 23:59 UTC.
- Entrega final: hasta el 13 de enero de 2027, 23:59 UTC.

Consulta siempre la [página oficial](https://www.kaggle.com/competitions/name-that-llm) por si la organización modifica fechas o reglas. No compartir datos de la competición con personas que no hayan aceptado sus reglas.
