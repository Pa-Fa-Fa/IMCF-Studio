# IMCF Anisótropo Studio — Manual de Usuario y Desarrollador

**IMCF Anisótropo Studio** es un entorno gráfico interactivo (Python + NiceGUI + SymPy + Matplotlib) que envuelve **FreeFEM++ v4.17** para resolver, visualizar y exportar simulaciones 2D del Flujo Inverso Anisótropo de Curvatura Media con obstáculo exterior ($\operatorname{IVP}_\Phi(\Omega; E_0) + \operatorname{OBS}(\partial\Omega)$) mediante aproximación $p$-capacitaria y transformación de Moser.

---

## 1. Requisitos e instalación

* **Sistema operativo:** Windows 10/11 (64 bits).
* **FreeFEM++:** v4.17 (o compatible v4.x con el plugin `iovtk.dll` incluido) en `PATH` o en `C:\Program Files (x86)\FreeFem++\FreeFem++.exe`.
* **Python:** 3.12 con entorno virtual ya configurado en `imcf_studio\.venv` a partir de [requirements.txt](requirements.txt):
  * `nicegui>=2.0.0` (interfaz web y ventana nativa)
  * `numpy>=1.26.0` (geometría y cálculos numéricos)
  * `matplotlib>=3.8.0` (gráficas `Agg` en PNG/SVG/PDF)
  * `sympy>=1.12.0` (análisis y compilación simbólica de curvas paramétricas y $\Phi(g_1, g_2)$)
  * `pywebview>=5.0.0` (soporte para modo ventana nativa `--native`)

Si alguna vez necesitas reconstruir el entorno desde cero:
```powershell
python -m venv imcf_studio\.venv
.\imcf_studio\.venv\Scripts\pip.exe install -r imcf_studio\requirements.txt
```

---

## 2. Modos de ejecución

Para evitar restricciones de `ExecutionPolicy` en PowerShell con scripts `.ps1`, utiliza el lanzador [run_app.bat](run_app.bat) (desde la raíz del proyecto o haciendo doble clic):

```powershell
# 1. Modo navegador (abre http://localhost:8080 automáticamente)
.\imcf_studio\run_app.bat

# 2. Modo ventana de escritorio nativa (pywebview)
.\imcf_studio\run_app.bat --native

# 3. Puerto personalizado o sin abrir navegador automáticamente
.\imcf_studio\run_app.bat --port 8081 --no-browser
```

Alternativas equivalentes:
```powershell
# Llamada directa a Python (sin scripts intermedios)
.\imcf_studio\.venv\Scripts\python.exe .\imcf_studio\app.py --native

# Ejecutando el script PowerShell saltando la política solo para esa llamada
powershell -ExecutionPolicy Bypass -File .\imcf_studio\run_app.ps1 -Native
```

---

## 3. Guía de la interfaz (UX/UI)

### Barra superior
* **Preset:** Carga cualquiera de los 6 ejemplos integrados o los presets personalizados guardados por el usuario.
* **Guardar Preset:** Abre un diálogo para guardar la configuración actual con nombre propio en `imcf_studio/presets.json` (aparecen marcados con `★`).
* **Exportar / Importar JSON:** Descarga o carga cualquier configuración completa (`RunConfig`) en formato `.json`.
* **Tema:** Selector en vivo entre 4 temáticas de color (*Midnight Indigo*, *Academic Paper*, *Emerald Lab*, *Warm Slate*).
* **Ejecutar FreeFEM++ / Cancelar:** Lanza la simulación asíncrona y permite abortar el subproceso `FreeFem++.exe` en curso si fuese necesario.

### Panel izquierdo (4 pestañas de configuración)

1. **Geometría ($\Omega$ y $E_0$):** Permite elegir independientemente entre 7 tipos de frontera para el dominio exterior $\Omega$ y el conjunto inicial interior $E_0$:
   * **Disco:** centro $(c_x, c_y)$ y radio $r$.
   * **Elipse:** centro $(c_x, c_y)$, semiejes $r_x, r_y$ y ángulo de rotación $\theta$ (en grados).
   * **Rectángulo / Cuadrado:** centro $(c_x, c_y)$, ancho, alto y rotación $\theta$.
   * **Polígono regular:** centro $(c_x, c_y)$, radio circunscrito $r$, número de lados $N \ge 3$ y rotación $\theta$.
   * **Polígono suavizado ($C^\infty$):** contorno suave que aproxima un $N$-ágono regular mediante la función gauge sin desbordamiento (*log-sum-exp*):
     $$\operatorname{lse}_q(\phi) = \max_k c_k(\phi) + \frac{1}{q}\log\!\left(\sum_{k=0}^{N-1} e^{q\,(c_k(\phi) - \max_j c_j(\phi))}\right), \qquad R(\phi) = \frac{r}{\operatorname{lse}_q(\phi)},$$
     donde $c_k(\phi) = \cos(\phi - 2\pi k/N)$ y $q$ controla la nitidez de las esquinas.
   * **Curva paramétrica:** expresiones `x(t)`, `y(t)` para $t \in [0, 2\pi]$ usando funciones seguras (`sin`, `cos`, `tan`, `exp`, `log`, `sqrt`, `abs`, `pi`, `E`), verificando cierre automático y orientación antihoraria.
   * **Vértices personalizados:** lista de pares `x, y` (uno por línea, mínimo 3 vértices), admitiendo formas no convexas; se reorientan automáticamente en sentido antihorario y se rechazan auto-intersecciones.

2. **Anisotropía ($\Phi$):**
   * **Isotrópica (`|g|`):** caso euclídeo estándar.
   * **Elíptica rotada:** $\Phi(g) = \sqrt{(a\,u_1)^2 + (b\,u_2)^2}$ en ejes rotados un ángulo $\theta$.
   * **Cristalina suavizada ($L^q$):** $\Phi(g) = \sqrt{\big(\sum_{k=0}^{N/2-1} \langle e_k, g\rangle^q\big)^{2/q} + \sigma^2 |g|^2}$ con $N$ par ($\ge 4$), exponente par $q$ y regularización $\sigma > 0$.
   * **Simbólica libre $\Phi(g_1, g_2)$ [SymPy]:** introduce cualquier expresión en `g1, g2`. El sistema verifica automáticamente positividad sobre $S^1$, $1$-homogeneidad positiva, simetría $\Phi(-g) = \Phi(g)$ y elipticidad fuerte $\lambda_{\min}(D^2 F) > 0$, muestra avisos si degenera y compila las expresiones $\Phi^2$, $\nabla F$ y $D^2 F$ con subexpresiones comunes (`sympy.cse`) directamente al código C++ de FreeFEM++.
     * *Ejemplo $\ell^4$ regularizada:* `sqrt((g1**4 + g2**4)**(1/2) + 0.05**2 * (g1**2 + g2**2))`
     * *Ejemplo anisotropía elíptica pesada:* `sqrt(2.5*g1**2 + 0.6*g1*g2 + 0.8*g2**2)`

3. **Solver y AdaptMesh:**
   * `pList` (ej. `2.0, 1.5, 1.25, 1.15, 1.10`), regularización $\varepsilon$ (por defecto `5e-10`), tolerancia de Newton (`1e-11`), iteraciones máximas (`40`), nodos iniciales en $\partial\Omega$ (`120`) y $\partial E_0$ (`80`).
   * **Adaptación anisótropa (`adaptmesh`):** pasadas (`0` a `3`), error métrico objetivo (`0.008`), $h_{\min}$ (`0.003`), $h_{\max}$ (`0.10`) y máximo de vértices (`25000`). Cada pasada adapta sobre la métrica conjunta **`[u, v]`** para resolver simultáneamente la capa límite exponencial de $v_p$ junto a $\partial E_0$ y la geometría de contacto/facetas de $u_p$.

4. **Gráficas y Exportación:**
   * Paleta (`turbo`, `viridis`, `plasma`, `inferno`, `magma`, `coolwarm`, `RdYlBu_r`), niveles automáticos o manuales (`u mín`, `u máx`, número de curvas), ángulo del corte 1D y exportación adicional a `.svg` y `.pdf`.
   * El botón **«Actualizar gráficas desde CSV»** regenera las imágenes inmediatamente a partir del último `solution_nodes.csv` sin volver a ejecutar FreeFEM++.

### Panel derecho (6 pestañas de trabajo)
1. **Previsualización:** Diagrama vectorial SVG de $E_0 \subset \Omega$ (haz clic sobre el lienzo para recolocar el centro de $E_0$), indicador de validez y margen $\partial E_0$–$\partial\Omega$, junto con la Forma de Wulff $\mathcal{W}_\Phi$ calculada vía vector de Cahn–Hoffman.
2. **Solución ($u_p$):** Mapa de calor y curvas de nivel a 300 DPI + botones de descarga directa (`solution_nodes.csv`, `solution_tris.csv`, `solution.vtu`, `solver.edp`, `config.json`, `PNG`, `SVG`, `PDF`).
3. **Mallas:** Comparativa lado a lado entre la triangulación inicial y la malla adaptada final con número de vértices (`nv`) y triángulos (`nt`).
4. **Corte 1D:** Perfil radial de $u_p$ a lo largo del rayo con origen $(c_x, c_y)$ de $E_0$ y ángulo configurado. En el caso isotrópico de discos concéntricos superpone automáticamente la solución exacta $p$-armónica $u_p^{\text{ex}}(r)$ y el límite IMCF $\log(r/r_0)$ reportando `errMax`.
5. **Consola y Diagnósticos:** Salida estándar de `FreeFem++.exe` en tiempo real y tabla estructurada con fase (`initial`, `adapt_1`, ...), $p$, iteraciones, residuo $\max|R_{\text{free}}|$, convergencia y triángulos.
6. **Historial y Comparador:** Listado de todas las ejecuciones guardadas en `imcf_studio/runs/` para recargar su configuración o ver sus figuras, y comparador visual y numérico **Run A vs Run B**.

---

## 4. Archivos exportados por ejecución (`imcf_studio/runs/<timestamp>_<nombre>/`)

| Archivo | Descripción |
|---|---|
| `solver.edp` | Script FreeFEM++ autogenerado y autocontenido (reproducible desde consola). |
| `config.json` | Configuración completa (`RunConfig`) usada en la simulación. |
| `metadata.json` | Resumen de métricas, tiempos, errores radiales y tabla de diagnósticos. |
| `solver.log` | Registro completo de la salida de FreeFEM++. |
| `mesh_initial_nodes.csv`, `mesh_initial_tris.csv` | Vértices (`x,y,label`) y conectividad de triángulos (`i0,i1,i2`) de la malla inicial. |
| `solution_nodes.csv`, `solution_tris.csv` | Solución final nodal (`x,y,v,u,boundary_label`) y triángulos finales (`i0,i1,i2`). |
| `solution.vtu` | Malla y campos `u`, `v` en formato VTK Unstructured Grid (`iovtk`), listo para abrir en **ParaView**. |
| `solution_contours.{png,svg,pdf}` | Figura de curvas de nivel y mapa de calor de $u_p$. |
| `meshes.{png,svg,pdf}` | Comparativa malla inicial vs malla adaptada. |
| `slice_1d.{png,svg,pdf}` | Perfil 1D radial (y validación analítica si aplica). |
| `wulff_shape.{png,svg,pdf}` | Forma de Wulff $\mathcal{W}_\Phi$ exportada. |

---

## 5. Arquitectura del código fuente

```text
imcf_studio/
├── app.py                  # Interfaz NiceGUI, estado reactivo, temas, historial y descargas
├── run_app.bat             # Lanzador Windows (sin restricciones de ExecutionPolicy)
├── run_app.ps1             # Lanzador PowerShell alternativo
├── requirements.txt        # Dependencias Python
├── presets.json            # Presets personalizados guardados por el usuario (creado al guardar)
├── runs/                   # Carpeta de resultados por ejecución
└── core/
    ├── __init__.py
    ├── models.py           # Dataclasses tipadas (ShapeConfig, AnisoConfig, SolverConfig, PlotConfig, RunConfig)
    ├── geometry.py         # Muestreo 2D, validación E_0 ⊂ Ω y generación de bordes FreeFEM++
    ├── anisotropy.py       # Validación SymPy, Forma de Wulff y generación C++ evalAniso(...)
    ├── edp_generator.py    # Plantilla solver.edp (P1/P0, Moser, Armijo, adaptmesh [u, v], CSV/VTK)
    ├── plotting.py         # Renderizado 300 DPI (PNG/SVG/PDF) desde CSV
    ├── runner.py           # Ejecución asíncrona de FreeFem++.exe y parser de diagnósticos
    └── presets.py          # 6 presets integrados, persistencia JSON y lectura del historial
```

---

## 6. Notas técnicas y solución de problemas

* **Límite $p \to 1^+$ en doble precisión (64 bits):** Tanto `FreeFem++` (`real` = C++ `double`) como el cálculo estándar trabajan en IEEE-754 de 64 bits. Como $v_p = e^{-u_p/(p-1)}$, valores de $p < 1.07$ pueden producir *underflow* en las esquinas más alejadas si $u_p \gtrsim 2.2$. El rango recomendado es $p_{\min} \in [1.08, 1.12]$.
* **Caché de fuentes de Matplotlib:** La aplicación fija `MPLCONFIGDIR` dentro de `imcf_studio/.mplconfig` para evitar rebuilds repetidos de fuentes o errores de permisos fuera de la carpeta de trabajo.
* **No se detecta `FreeFem++.exe`:** Comprueba que FreeFEM++ está instalado en `C:\Program Files (x86)\FreeFem++` o `C:\Program Files\FreeFem++`, o añade su carpeta al `PATH` del sistema.
* **Error de política de ejecución en PowerShell con `.ps1`:** Usa `.\imcf_studio\run_app.bat` (o `.\imcf_studio\run_app.bat --native`), que no requiere cambiar la política de ejecución de Windows.
