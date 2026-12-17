# IMCF Anisótropo Studio — Manual de Usuario y Desarrollador

**IMCF Anisótropo Studio** es un entorno gráfico interactivo (Python + NiceGUI + SymPy + Matplotlib) que envuelve **FreeFEM++ v4.17** para resolver, visualizar y exportar simulaciones 2D del Flujo Inverso Anisótropo de Curvatura Media con obstáculo exterior ($\operatorname{IVP}_\Phi(\Omega; E_0) + \operatorname{OBS}(\partial\Omega)$) mediante aproximación $p$-capacitaria y transformación de Moser.

---

## 1. Requisitos e instalación

* **Sistema operativo:** Windows 10/11 (64 bits).
* **FreeFEM++:** v4.17 (o compatible v4.x con el plugin `iovtk.dll` incluido) en `PATH` o en `C:\Program Files (x86)\FreeFem++\FreeFem++.exe`.
* **Python:** 3.12 con entorno virtual ya configurado en `imcf_studio\.venv` a partir de [requirements.txt](requirements.txt):
  * `nicegui>=3.0.0` (interfaz web y ventana nativa)
  * `numpy>=1.26.0` (geometría y cálculos numéricos)
  * `matplotlib>=3.8.0` (gráficas `Agg` thread-safe en PNG/SVG/PDF)
  * `sympy>=1.12.0` (análisis y compilación simbólica segura AST de curvas paramétricas y $\Phi(g_1, g_2)$)
  * `pywebview>=5.0.0` (soporte para modo ventana nativa `--native`)
  * `pytest>=8.0.0` (suite automatizada en `imcf_studio/tests/`)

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
* **Preset:** Carga cualquiera de los 8 ejemplos integrados (incluyendo el Ej. 7 en **Corona de Wulff elíptica H4** y el Ej. 8 de **múltiples obstáculos $E_0$ coalescentes**) o los presets personalizados guardados por el usuario.
* **Guardar / Borrar Preset:** Guarda la configuración actual con nombre propio en `imcf_studio/presets.json` (aparecen marcados con `★`) o elimina el preset personalizado activo.
* **Exportar / Importar JSON:** Descarga o carga cualquier configuración completa (`RunConfig`) en formato `.json`.
* **Tema:** Selector en vivo entre 4 temáticas de color (*Midnight Indigo*, *Academic Paper*, *Emerald Lab*, *Warm Slate*).
* **Ejecutar Solver / Cancelar / Apagar:** Lanza la simulación asíncrona (FreeFEM++ o motor nativo C++ AVX2/OpenMP), permite abortar el proceso en curso o apagar limpiamente el servidor NiceGUI con un clic sin recurrir a `Ctrl+C`.
* **Auto-nombrar:** Genera automáticamente un título descriptivo junto al campo de nombre a partir de la geometría, anisotropía, $p_{\text{final}}$ y motor activo.

### Panel izquierdo (4 pestañas de configuración)

1. **Geometría ($\Omega$ y $E_0 = \bigcup_k E_0^{(k)}$):** Permite añadir múltiples componentes disjuntas en $E_0$ (`+ Añadir` / `- Quitar` junto al selector de obstáculo) y elegir independientemente entre 7 tipos de frontera para $\Omega$ y cada componente de $E_0$:
   * **Disco:** centro $(c_x, c_y)$ y radio $r$.
   * **Elipse:** centro $(c_x, c_y)$, semiejes $r_x, r_y$ y ángulo de rotación $\theta$ (en grados).
   * **Rectángulo / Cuadrado:** centro $(c_x, c_y)$, ancho, alto y rotación $\theta$.
   * **Polígono regular:** centro $(c_x, c_y)$, radio circunscrito $r$, número de lados $N \ge 3$ y rotación $\theta$.
   * **Polígono suavizado ($C^\infty$):** contorno suave que aproxima un $N$-ágono regular mediante la función gauge sin desbordamiento (*log-sum-exp*) alineada con el polígono regular (`r` como circunradio asintótico y vértices en $2\pi k/N$):
     $$\operatorname{lse}_q(\phi) = \max_k c_k(\phi) + \frac{1}{q}\log\!\left(\sum_{k=0}^{N-1} e^{q\,(c_k(\phi) - \max_j c_j(\phi))}\right), \qquad R(\phi) = \frac{r\cos(\pi/N)}{\operatorname{lse}_q(\phi)},$$
     donde $c_k(\phi) = \cos(\phi - 2\pi(k + 0.5)/N)$ son las normales a las caras y $q$ controla la nitidez de las esquinas.
   * **Curva paramétrica:** expresiones `x(t)`, `y(t)` para $t \in [0, 2\pi]$ analizadas mediante gramática AST segura (sin `eval`/`sympify`, permitiendo `sin`, `cos`, `tan`, `exp`, `log`, `sqrt`, `abs`, `pi`, `E`), verificando cierre automático y orientación antihoraria.
   * **Vértices personalizados:** lista de pares `x, y` en coordenadas absolutas (uno por línea, mínimo 3 vértices), admitiendo formas no convexas; deduplica el vértice de cierre repetido, reorienta en sentido antihorario y rechaza auto-intersecciones.

2. **Anisotropía ($\Phi$):**
   * **Isotrópica (`|g|`):** caso euclídeo estándar.
   * **Elíptica rotada:** $\Phi(g) = \sqrt{(a\,u_1)^2 + (b\,u_2)^2}$ en ejes rotados un ángulo $\theta$.
   * **Cristalina suavizada ($L^q$):** $\Phi(g) = \sqrt{\big(\sum_{k=0}^{N/2-1} \langle e_k, g\rangle^q\big)^{2/q} + \sigma^2 |g|^2}$ con $N$ par ($\ge 4$), exponente par $q$ y regularización $\sigma > 0$.
   * **Simbólica libre $\Phi(g_1, g_2)$ [AST + SymPy]:** introduce cualquier expresión en `g1, g2`. El sistema analiza la expresión de forma segura (sin `eval`), exige estrictamente positividad sobre $S^1$, $1$-homogeneidad positiva, regularidad $C^2$ en $S^1$ y elipticidad fuerte $\lambda_{\min}(D^2 F) > 0$. Si $\Phi$ es **asimétrica** ($\Phi(-g) \neq \Phi(g)$), emite aviso y genera automáticamente el evaluador $\Phi(-\nabla v)$ coherente con la orientación exterior del flujo.

3. **Solver y AdaptMesh:**
   * `pList` (ej. `2.0, 1.5, 1.25, 1.15, 1.10`), regularización $\varepsilon$ (por defecto `5e-10`), tolerancia de Newton (`1e-11`), iteraciones máximas (`40`), nodos iniciales en $\partial\Omega$ (`120`) y $\partial E_0$ (`80`).
   * **Adaptación anisótropa (`adaptmesh`):** pasadas (`0` a `3`), error métrico objetivo (`0.008`), $h_{\min}$ (`0.003`), $h_{\max}$ (`0.10`) y máximo de vértices (`25000`). Cada pasada adapta sobre la métrica conjunta **`[uAdapt, v]`** (separando el recorte gráfico `clipLow` en $\partial\Omega$ del campo de adaptación) y selecciona tras remallar la semilla de menor energía entre interpolación lineal de $v$ y reconstrucción desde $u$, activando búsqueda lineal cuadrática en Armijo y homotopía corta en $\varepsilon$ ante pasos amortiguados en esquinas.
   * **Motor numérico y formulación $p \to 1^+$:** selector entre **FreeFEM++ v4.17**, **C++ Nativo AVX2/OpenMP (`double` 64 bits)** y **C++ Nativo AVX2/OpenMP (`dd_real` 106 bits)**, además de elegir entre la formulación capacitaria en $v_p$ y la **formulación directa logarítmica en $u_p$** (con parámetros $\varepsilon_u$ y $p_{\text{switch}}$ para alcanzar $p \to 1.02$ sin colapso por regularización).

4. **Gráficas y Exportación:**
   * Paleta (`turbo`, `viridis`, `plasma`, `inferno`, `magma`, `coolwarm`, `RdYlBu_r`), niveles automáticos o manuales (`u mín`, `u máx`, número de curvas), ángulo del corte 1D y exportación adicional a `.svg` y `.pdf`.
   * El botón **«Actualizar gráficas desde CSV»** regenera las imágenes inmediatamente a partir del último `solution_nodes.csv` sin volver a ejecutar FreeFEM++.

### Panel derecho (7 pestañas de trabajo)
1. **Previsualización:** Diagrama vectorial SVG interactivo de $\bigcup_k E_0^{(k)} \subset \Omega$ (haz clic sobre el lienzo para recolocar el centro de la componente activa de $E_0$), indicador de validez y disjunción, Forma de Wulff $\mathcal{W}_\Phi$ y perfil polar $\Phi(\cos\theta, \sin\theta)$.
2. **Solución ($u_p$):** Mapa de calor y curvas de nivel a 300 DPI (con aviso automático si `Área(Φ(∇v) ≤ ε) >= 10%`) + botones de descarga directa (`solution_nodes.csv`, `solution_tris.csv`, `solution.vtu`, `solver.edp`, `config.json`, `PNG`, `SVG`, `PDF`).
3. **Mallas:** Comparativa lado a lado entre la triangulación inicial y la malla adaptada final con número de vértices (`nv`) y triángulos (`nt`).
4. **Corte 1D:** Perfil radial de $u_p$ a lo largo del rayo con origen en el centroide de $E_0$ y ángulo configurado. En discos concéntricos isotrópicos y en coronas de Wulff elípticas (H4) superpone automáticamente la solución exacta analítica (incluida la rama logarítmica en $p = 2$) y el límite IMCF $\log(r_\Phi/r_0)$ reportando `errMax`.
5. **Consola y Diagnósticos:** Salida en vivo de FreeFEM++ / C++, resumen geométrico del IMCF ($P_\Phi(E_0)$, cota exponencial $\max e^{-t}P_\Phi(\{u_p < t\})/P_\Phi(E_0)$, área regularizada y violaciones P.M.), tabla estructurada de convergencia por fase y gráfica semilogarítmica `convergence.png` de residuos por iteración.
6. **Historial y Comparador:** Listado de todas las ejecuciones guardadas en `imcf_studio/runs/` para recargar su configuración o ver sus figuras, y comparador **Run A vs Run B** con escala común de niveles opcional, diferencias de configuración y fila $\Delta(B - A)$.
7. **Barridos:** Barrido automatizado sobre resolución de malla (`nbnd`), exponente $p$ o regularización $\varepsilon$, generando `sweep_results.csv` y gráfica `log-log` de tasas de convergencia.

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
| `convergence.{png,svg,pdf}` | Historial semilogarítmico de convergencia Newton–Armijo (`[ITER]`). |
| `wulff_shape.{png,svg,pdf}` | Forma de Wulff $\mathcal{W}_\Phi$ exportada. |

---

## 5. Arquitectura del código fuente

```text
imcf_studio/
├── app.py                  # Interfaz NiceGUI (7 pestañas, barridos, apagado limpio, multi-E0)
├── run_app.bat             # Lanzador Windows (sin restricciones de ExecutionPolicy)
├── run_app.ps1             # Lanzador PowerShell alternativo
├── requirements.txt        # Dependencias Python
├── presets.json            # Presets personalizados guardados por el usuario (creado al guardar)
├── runs/                   # Carpeta de resultados por ejecución y barridos
├── cpp_engine/
│   ├── dd_real.hpp         # Aritmética Double-Double (~106 bits, FMA) sin dependencias externas
│   ├── sparse_ldlt.hpp     # Permutación RCM + factorización skyline LDL^T en double/dd_real
│   ├── anisotropy.hpp      # Evaluadores templatizados (isotrópica, elíptica, cristalina L^q)
│   ├── imcf_cpp_solver.cpp # Ensamblado OpenMP + Newton-Armijo + homotopía epsilon
│   ├── build_msvc.bat      # Compilación MSVC x64 (/O2 /std:c++17 /arch:AVX2 /openmp)
│   └── CMakeLists.txt      # Configuración CMake portable
└── core/
    ├── __init__.py
    ├── models.py           # Dataclasses tipadas + SolverConfig(backend, formulation) + e0_extra
    ├── safe_expr.py        # Analizador AST seguro (sin eval) y emisor C++ para FreeFEM++
    ├── geometry.py         # Muestreo 2D, validación multi-E0 disjunta y generación de bordes
    ├── anisotropy.py       # Validación AST+SymPy, Wulff, evalAniso y snippets C++ inline
    ├── edp_generator.py    # Plantillas solver.edp (v_p + u_direct) y mesh_only/adapt_only para C++
    ├── diagnostics.py      # Perímetro anisótropo P_Phi({u_p < t}) (suma sobre E_0) y reg.
    ├── plotting.py         # Renderizado 300 DPI (solución, mallas, corte 1D, convergencia, Wulff)
    ├── runner.py           # Pipeline híbrido FreeFEM++ / C++, parser [ITER]/[DIAG] y VTU ASCII
    ├── sweep.py            # Barridos automatizados de convergencia en (h, p, epsilon)
    └── presets.py          # 8 presets integrados (incl. Corona H4 y multi-E0), JSON y historial
```

---

## 6. Notas técnicas y solución de problemas

* **Límite $p \to 1^+$ en doble precisión (64 bits) y efecto de $\varepsilon$:** Tanto `FreeFem++` (`real` = C++ `double`) como Python trabajan en IEEE-754 `binary64` (mínimo normal $\approx 2.23\times 10^{-308}$). La degradación para $p \lesssim 1.07$ no ocurre por *underflow* de exponente, sino por pérdida de dígitos relativos frente a $v = 1$ (cuando el rango dinámico supera $1/\epsilon_{\text{mach}} \approx 4.5\times 10^{15}$) y por dominancia de $\varepsilon = 5\times 10^{-10}$ cuando $|\nabla v_p| \lesssim \varepsilon$ (sesgo $(\varepsilon/v)^2$ en la ecuación de Moser). El rango recomendado sigue siendo $p_{\min} \in [1.08, 1.12]$.
* **Seguridad de red:** Por defecto la aplicación escucha únicamente en `127.0.0.1` (puedes cambiarlo explícitamente con `--host` si lo necesitas).
* **Caché de fuentes de Matplotlib:** La aplicación fija `MPLCONFIGDIR` dentro de `imcf_studio/.mplconfig` para evitar rebuilds repetidos de fuentes o errores de permisos fuera de la carpeta de trabajo.
* **No se detecta `FreeFem++.exe`:** Comprueba que FreeFEM++ está instalado en `C:\Program Files (x86)\FreeFem++` o `C:\Program Files\FreeFem++`, o añade su carpeta al `PATH` del sistema.
* **Error de política de ejecución en PowerShell con `.ps1`:** Usa `.\imcf_studio\run_app.bat` (o `.\imcf_studio\run_app.bat --native`), que no requiere cambiar la política de ejecución de Windows.
