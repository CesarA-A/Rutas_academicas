# Contrato de interfaces de Atlas AI

**Versión:** 0.1 (borrador del 14 dic 2026) · **Se congela:** 16 dic 2026 · **Responsable:** César · **Revisor:** Nicole

## 1. Propósito

Este documento fija qué datos entran al sistema y qué devuelve cada módulo, para que la integración de enero no se rompa por formatos distintos. Cada integrante programa su módulo contra este contrato. Cualquier cambio posterior se hace por Pull Request sobre este archivo, con la aprobación de los cuatro.

Los módulos son:

| Módulo | Responsable | Función |
|---|---|---|
| Agrupamiento | César | Ubica al usuario en una familia vocacional (K-Means con O*NET). |
| Clasificación | Nicole | Recomienda las carreras más compatibles (KNN y Random Forest con Career Advisor). |
| Regresión salarial | David | Estima un salario a partir de las habilidades. |
| Ruta de cursos | Mauricio | Arma la ruta de Udemy según carrera, presupuesto, plazo y nivel. |

## 2. Convenciones

- Todas las entradas y salidas son diccionarios de Python, serializables a JSON.
- Los nombres de campos van en minúsculas y con guion bajo.
- Los puntajes de intereses van de 0 a 1.
- Un dato que el usuario no contestó se pasa como `null` (en Python, `None`). El modelo lo rellena con el imputador. Ningún módulo debe fallar por un `null`.
- **Ningún módulo lanza una excepción por falta de resultados.** Devuelve su estructura con el campo `mensaje` explicando qué pasó.
- Cada salida incluye `contrato_version` para detectar formatos desactualizados.

## 3. Entrada común: `perfil_usuario`

| Campo | Tipo | Rango o valores | Lo usa | Si falta |
|---|---|---|---|---|
| `intereses_riasec` | lista de 6 floats | 0 a 1, en orden R, I, A, S, E, C | César, Nicole (si aplica) | Obligatorio |
| `respuestas_career` | diccionario columna a valor | Las columnas finales de Career Advisor, con la escala del dataset | Nicole | Cada valor puede ser `null` |
| `habilidades` | diccionario columna a valor | Las columnas finales del dataset de salarios, con la escala del dataset | David | Cada valor puede ser `null` |
| `presupuesto_usd` | float | 0 o más | Mauricio | Obligatorio |
| `plazo_semanas` | entero | 1 o más | Mauricio | Obligatorio |
| `horas_semanales` | entero | 1 o más | Mauricio | Obligatorio |
| `nivel` | texto | `principiante`, `intermedio` o `avanzado` | Mauricio | Por defecto `principiante` |
| `carrera_elegida` | texto o `null` | Una carrera del Top del clasificador | Mauricio | Si es `null`, se usa la primera del Top |

Las claves de `respuestas_career` y de `habilidades` se fijan en las semanas 3 y 4, cuando cada modelo se reentrene con sus columnas más importantes. Hasta entonces, se usa el subconjunto que cada quien tenga en su versión v1.

## 4. Salida de cada módulo

### César: agrupamiento

| Campo | Tipo | Descripción |
|---|---|---|
| `cluster_id` | entero | Número del grupo asignado. |
| `arquetipo` | texto | Nombre que el equipo le dio al grupo (por ejemplo "Analítico-Tech"). |
| `mensaje` | texto o `null` | Aviso si algo falló o faltó. |

### Nicole: clasificación

| Campo | Tipo | Descripción |
|---|---|---|
| `top` | lista de diccionarios | Las `TOP_N` carreras más probables, de mayor a menor. Cada elemento trae `carrera` (texto) y `probabilidad` (float de 0 a 1). |
| `entropia` | float | Entropía de Shannon de las probabilidades del modelo. |
| `pregunta_sugerida` | texto o `null` | Nombre de la columna que mejor desempata, si la entropía supera el umbral. |
| `mensaje` | texto o `null` | Aviso si algo falló o faltó. |

`TOP_N` es una constante del proyecto. **Por decidir:** 3 o 5.

### David: regresión salarial

| Campo | Tipo | Descripción |
|---|---|---|
| `aplica` | booleano | `false` si el perfil no es de tecnología y el módulo no debe mostrarse. |
| `salario_estimado` | float o `null` | Salario estimado, en la unidad del dataset. |
| `unidad` | texto | Unidad del valor (en el dataset es `salary_lpa`). |
| `mensaje` | texto o `null` | Aviso si algo falló o faltó. |

### Mauricio: ruta de cursos

| Campo | Tipo | Descripción |
|---|---|---|
| `carrera_usada` | texto | Carrera para la que se armó la ruta. |
| `categoria_udemy` | texto o `null` | Categoría de Udemy asignada por la tabla de mapeo. |
| `ruta` | lista de diccionarios | Cursos ordenados por `score`. Cada uno trae `curso`, `nivel`, `precio_usd`, `horas` y `score`. Puede ser una lista vacía. |
| `costo_total_usd` | float | Suma de los precios de la ruta. |
| `semanas_estimadas` | float o `null` | Semanas para completarla según `horas_semanales`. |
| `mensaje` | texto o `null` | Explicación cuando no hay ruta. |
| `alternativa` | texto o `null` | Sugerencia cuando no hay ruta. |

## 5. Mapeo de carrera a categoría de Udemy

Cada carrera que pueda devolver el clasificador de Nicole debe tener una categoría de Udemy o una respuesta de respaldo. La tabla vive en `data/mappings/carrera_area_udemy.csv` y se copia aquí cuando esté lista.

| Carrera (valor de `CareerOption`) | Categoría de Udemy | Estado |
|---|---|---|
| *Por llenar con las carreras de la demo* | | Pendiente |

Reglas:

- Una carrera sin categoría se guarda con la categoría vacía y activa el caso "carrera sin mapeo" de la sección 6.
- Los nombres de carrera deben coincidir letra por letra con los de `CareerOption`.
- **Por decidir:** el dataset de Udemy. El plan usaba `andrewmvd/udemycourses`, que cubre cuatro áreas (Web Design, Business Finance, Graphic Design y Musical Instruments). La issue menciona otro dataset con 13 categorías. La tabla se arma con las categorías del dataset que se elija.

## 6. Respuestas cuando no hay ruta

El módulo de Mauricio nunca devuelve un error. En estos casos devuelve `ruta` vacía y llena `mensaje` y `alternativa`:

| Caso | `mensaje` | `alternativa` |
|---|---|---|
| No hay cursos dentro del presupuesto | "No encontramos cursos dentro de tu presupuesto para esta carrera." | Mostrar los cursos gratuitos del área, o indicar el presupuesto mínimo que permitiría una ruta. |
| No hay cursos que quepan en el plazo | "Con tus horas semanales no alcanza el plazo indicado." | Mostrar la ruta con el plazo que necesita. |
| No hay cursos del nivel indicado | "No hay cursos de ese nivel en esta área." | Mostrar cursos del nivel más cercano. |
| La carrera no tiene categoría | "Todavía no tenemos cursos para esta carrera." | Ofrecer la siguiente carrera del Top que sí tenga categoría. |

## 7. Ejemplo completo

Los nombres de las columnas en `respuestas_career` y `habilidades` son ilustrativos.

Entrada:

```json
{
  "contrato_version": "0.1",
  "intereses_riasec": [0.8, 0.6, 0.2, 0.4, 0.3, 0.5],
  "respuestas_career": {"columna_1": 4, "columna_2": null},
  "habilidades": {"habilidad_1": 3, "habilidad_2": 4},
  "presupuesto_usd": 50,
  "plazo_semanas": 12,
  "horas_semanales": 6,
  "nivel": "principiante",
  "carrera_elegida": null
}
```

Salida del pipeline:

```json
{
  "contrato_version": "0.1",
  "cesar": {"cluster_id": 2, "arquetipo": "Analítico-Tech", "mensaje": null},
  "nicole": {
    "top": [
      {"carrera": "carrera_1", "probabilidad": 0.41},
      {"carrera": "carrera_2", "probabilidad": 0.27},
      {"carrera": "carrera_3", "probabilidad": 0.12}
    ],
    "entropia": 2.1,
    "pregunta_sugerida": null,
    "mensaje": null
  },
  "david": {"aplica": true, "salario_estimado": 6.5, "unidad": "salary_lpa", "mensaje": null},
  "mauricio": {
    "carrera_usada": "carrera_1",
    "categoria_udemy": "categoria_1",
    "ruta": [
      {"curso": "curso_1", "nivel": "Beginner", "precio_usd": 0.0, "horas": 4.5, "score": 0.9}
    ],
    "costo_total_usd": 0.0,
    "semanas_estimadas": 1.0,
    "mensaje": null,
    "alternativa": null
  }
}
```

## 8. Esqueleto del pipeline

`src/pipeline.py` expone una función principal y una función por módulo. Al inicio las de los módulos son stubs que devuelven datos de ejemplo con el formato de la sección 4, y cada integrante las reemplaza con su modelo real.

| Función | Recibe | Devuelve |
|---|---|---|
| `ejecutar_pipeline(perfil_usuario)` | El diccionario de la sección 3 | El diccionario de la sección 7 |
| `modulo_cesar(perfil_usuario)` | El perfil completo | La salida de César |
| `modulo_nicole(perfil_usuario)` | El perfil completo | La salida de Nicole |
| `modulo_david(perfil_usuario)` | El perfil completo | La salida de David |
| `modulo_mauricio(perfil_usuario, carrera)` | El perfil y la carrera elegida | La salida de Mauricio |

El pipeline decide la carrera para Mauricio así: usa `carrera_elegida` si viene en el perfil, y si no, la primera de `top`.

## 9. Puntos por decidir antes de congelar

1. `TOP_N`: 3 o 5.
2. Dataset de Udemy: cuatro áreas o 13 categorías.
3. Cómo se muestra el salario al usuario, porque `salary_lpa` es la unidad del dataset y no una moneda local.
4. Los valores reales del campo de nivel en el dataset de Udemy, para convertir `principiante`, `intermedio` y `avanzado`.
5. Las claves finales de `respuestas_career` y `habilidades` tras reducir las columnas.

## 10. Confirmación

Cada integrante confirma en la issue que su módulo cumple este contrato.

- [ ] César
- [ ] Nicole
- [ ] David
- [ ] Mauricio
