# Guía de Contribución — Atlas AI

Este documento define las reglas de trabajo del equipo para mantener `main` estable y reproducible durante todo el proyecto.

---

## 1. Ramas y flujo de trabajo

- **Prohibido hacer `push` directo a `main`.** Todo cambio entra mediante Pull Request (PR).
- **Convención de nombres de rama:**
  - `feat/<nombre>-<modulo>` (ej. `feat/mauricio-udemy-modelo-v1`, `feat/equipo-docs-plantillas`)
  - `fix/<nombre>-<descripcion>`
  - `docs/<nombre>-<descripcion>`
- Crea siempre tu rama a partir de `origin/main` actualizado:
  ```bash
  git fetch origin
  git checkout -b feat/<nombre>-<modulo> origin/main
  ```

---

## 2. Calendario de Pull Requests

- **PR listo:** miércoles.
- **Corte semanal de PR y merge:** **jueves 23:59**.
- **Revisión par obligatoria (SLA 48 h):** ningún integrante revisa ni aprueba su propio PR.
- Vincula siempre la issue correspondiente en la descripción del PR usando `Closes #<número>`.

---

## 3. Matriz central de revisión de PR

| Corte | César (`@CesarA-A`) revisa a | Nicole (`@NMartAlb`) revisa a | David (`@DavidHerndz`) revisa a | Mauricio (`@Maurisantiagol`) revisa a |
|---|---|---|---|---|
| **17 dic** | Nicole | David | Mauricio | César |
| **7 ene** | David | Nicole | Mauricio | César |
| **14 ene** | Mauricio | Nicole | César | César *(suplente)* |
| **21 ene** | Nicole | César | Mauricio | David |

*(Si el revisor asignado no puede responder dentro del SLA de 48 h, toma su lugar el siguiente integrante en la rotación.)*

---

## 4. Definición de Hecho (DoD)

Un PR se considera listo para revisión y merge únicamente cuando cumple con:
1. El código o notebook corre desde cero sin errores.
2. Las métricas aplicables (RMSE, MAE, R², Accuracy, F1, Silhouette, etc.) están reportadas y verificadas.
3. La documentación correspondiente (`README.md`, fichas técnicas o comentarios) está actualizada.
4. No se incluyen archivos temporales, credenciales ni datos privados innecesarios.
5. El PR cuenta con aprobación de revisión par. *«Casi listo» no cuenta.*

---

## 5. Protocolo ante bloqueos

Si te bloqueas con un error técnico o una dependencia:
1. Comenta el **mismo día** en la issue correspondiente con el error exacto y captura/salida de consola.
2. Mueve la tarjeta de la issue a **Bloqueado** en el GitHub Project.
3. Avisa al equipo para desbloquearlo antes del corte del jueves.
