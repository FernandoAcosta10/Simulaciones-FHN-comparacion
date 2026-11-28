# ============================================================
# Simulación del modelo Hodgkin-Huxley modificado por cortisol
# ============================================================

# ─── Importaciones generales ────────────────────────────────
import numpy as np

# ─── Gráficas ────────────────────────────────────────────────
import matplotlib.pyplot as plt
from matplotlib import rc
from matplotlib.colors import ListedColormap, BoundaryNorm

# ─── Exportación ────────────────────────────────────────────────
from pathlib import Path
CARPETA_PROYECTO = Path(__file__).resolve().parent    # Este archivo
CARPETA_IMAGENES = CARPETA_PROYECTO / "imagenes"      # Para figuras
CARPETA_IMAGENES.mkdir(parents=True, exist_ok=True)   # Si no existe

# ─── Configuración LaTeX para Matplotlib ─────────────────────
def configurar_latex(usar_latex=False):
    """
    Configura el motor de renderizado de texto matemático.

    Parámetros
    ----------
    usar_latex : bool
        False: utiliza Mathtext (motor interno de Matplotlib).
        True: utiliza una instalación externa de LaTeX.
    """
    plt.rcParams.update({
        "text.usetex": usar_latex,
        "font.family": "serif",
    })

class HH_RK4_Barrett:
    # ───────────────────────────────────────────────────────────────────────
    #             Establecimiento del modelo HH-Barrett
    # ───────────────────────────────────────────────────────────────────────
    
    # ──────────────────────────────────────────────────
    #                  Parámetros
    # ──────────────────────────────────────────────────
    Cm  = 1.0       # uF/cm^2
    gNa = 120.0     # mS/cm^2
    gK  = 36.0      # mS/cm^2
    gL  = 0.3       # mS/cm^2
    ENa = 50.0      # mV
    EK  = -77.0     # mV
    EL  = -54.4     # mV
    A_max=0.41

    # ──────────────────────────────────────────────────
    #           Funciones de compuerta
    # ──────────────────────────────────────────────────
    def alpha_m(self, V): return np.where(np.abs(V + 40) < 1e-7, 1.0,  0.1*(V+40)/(1-np.exp(-(V + 40)/10)))
    def beta_m (self, V): return 4*np.exp(-(V+65)/18)
    def alpha_n(self, V_eff):
        return np.where(np.abs(V_eff + 55) < 1e-7, 0.1, 0.01*(V_eff+55)/(1-np.exp(-(V_eff + 55)/10)))
    def beta_n (self, V_eff):
        return 0.125*np.exp(-(V_eff + 65)/80)
    def alpha_h(self, V): return 0.07*np.exp(-(V+65)/20)
    def beta_h (self, V): return 1/(1+np.exp(-(V+35)/10))

    # ──────────────────────────────────────────────────
    #              Límites estacionarios
    # ──────────────────────────────────────────────────
    def m_inf(self, V): return self.alpha_m(V) / (self.alpha_m(V) + self.beta_m(V))
    def h_inf(self, V): return self.alpha_h(V) / (self.alpha_h(V) + self.beta_h(V))
    def n_inf(self, V):
        V_eff = V - self.delta_V()  # Aplicar shift
        return self.alpha_n(V_eff) / (self.alpha_n(V_eff) + self.beta_n(V_eff))
    

    # ──────────────────────────────────────────────────
    #           Derivadas del modelo
    # ──────────────────────────────────────────────────
    def hh_derivadas(self, t, y, Iext):
        V, m, h, n = y
        # Calcular V efectivo con shift de cortisol
        V_eff = V - self.delta_V()
        INa = self.gNa * (m**3) * h * (V - self.ENa)
        IK  = self.gK * (n**4) * (V - self.EK)
        IL  = self.gL * (V - self.EL)
        dVdt = (Iext(t) - INa - IK - IL) / self.Cm
        dmdt = self.alpha_m(V) * (1.0 - m) - self.beta_m(V) * m
        dhdt = self.alpha_h(V) * (1.0 - h) - self.beta_h(V) * h
        dndt = self.alpha_n(V_eff) * (1.0 - n) - self.beta_n(V_eff) * n
        return np.array([dVdt, dmdt, dhdt, dndt])
    
    # ──────────────────────────────────────────────────
    #           Simulación del modelo
    # ──────────────────────────────────────────────────

    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    #           Condiciones iniciales
    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    def __init__(self, V0, I_salto, t_sim, GC):
        self.GC    = GC
        self.m0    = self.m_inf(V0)
        self.n0    = self.n_inf(V0)
        self.h0    = self.h_inf(V0)
        self.I0    = I_salto[0]
        self.I0_ti = I_salto[1]
        self.I0_tf = I_salto[2]
        self.t_sim = t_sim
        self.y0    = np.array([V0, self.m0, self.h0, self.n0])

    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    #    Modificación por desplazamiento del voltaje
    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    def delta_V(self):
        delta_V_max = 14.0  # mV, de neuronas PVN nativas (Figura 6C)
        k = 1.0             # Coeficiente de Hill (sin cooperatividad)
        C_semimax = 1.0     # uM, estimado de Figura 7E, en el intervalo [0.1, 1] uM
        return delta_V_max * (self.GC**k) / (self.GC**k + C_semimax**k)

    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    #               Corriente externa
    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    def I_salto(self):
        def Iext(t):
            return self.I0 if (self.I0_ti <= t <= self.I0_tf) else 0.0
        return Iext
    
    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    #          Ecuaciones de Runge-Kutta 4
    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    def rk4_paso(self, func, t, y, h, Iext):
        k1 = func(t, y, Iext)
        k2 = func(t + 0.5*h, y + 0.5*h*k1, Iext)
        k3 = func(t + 0.5*h, y + 0.5*h*k2, Iext)
        k4 = func(t + h,     y + h*k3    , Iext)
        return y + (h/6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4)

    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    #          Simulación por Runge-Kutta 4
    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    def simular_RK4(self):
        self.dt = 0.01     # ms Tamaño del paso en cada etapa de RK.
        self.ts = np.arange(0.0, self.t_sim + self.dt, self.dt)
        self.ys = np.zeros((len(self.ts), 4))
        self.ys[0] = self.y0
        self.Iext = self.I_salto()
        for i in range(len(self.ts)-1): # Cuántos ms se quieren simular
            t = self.ts[i]
            self.ys[i+1] = self.rk4_paso(self.hh_derivadas, t, self.ys[i], self.dt, self.Iext)
        self.Vs = self.ys[:,0]
        self.ms = self.ys[:,1]
        self.hs = self.ys[:,2]
        self.ns = self.ys[:,3]

    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    #             Verificar simulación
    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    def verificar_simulacion(self):
        atributos_requeridos = ["ts", "ys", "Vs", "ms", "hs", "ns"]
        atributos_faltantes = [nombre for nombre in atributos_requeridos if not hasattr(self, nombre)]

        if atributos_faltantes:
            raise RuntimeError(
                "El objeto todavía no ha sido simulado. "
                "Primero debes ejecutar objeto.simular_RK4(). "
                "Atributos faltantes: "
                + ", ".join(atributos_faltantes)
            )

        # Si, como conjunto, se tienen más de dos longitudes distintas, genera un error
        longitudes = {len(self.ts), len(self.Vs), len(self.ms), len(self.hs), len(self.ns)} # Conjunto de longitudes
        if len(longitudes) != 1:
            raise RuntimeError("Los arreglos de la simulación no tienen longitudes consistentes.")
        
        return True

    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    #          Gráfica del potencial de acción
    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    def graficar_potencial(self,
        guardar=False,
        ruta=CARPETA_IMAGENES,
        nombre_archivo="HHB_simulacion_potencial.pdf"
    ):
        plt.figure(figsize=(10,6))
        plt.subplot(2,1,1)
        plt.plot(self.ts, self.Vs)
        plt.title(r"Simulación del modelo HH-Cortisol a 10 $\mu$M")
        plt.ylabel('V (mV)')
        plt.subplot(2,1,2)
        plt.plot(self.ts, self.ms, label='m')
        plt.plot(self.ts, self.hs, label='h')
        plt.plot(self.ts, self.ns, label='n')
        plt.ylabel('Curvas de Activación')
        plt.xlabel('t (ms)')
        plt.legend()
        # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
        if guardar:
            if ruta is None:
                ruta_completa = Path(nombre_archivo)
            else:
                ruta_completa = Path(ruta) / nombre_archivo
            ruta_completa.parent.mkdir(parents=True,exist_ok=True)
            plt.savefig(ruta_completa, bbox_inches="tight", format="pdf")
        plt.show()

        

    # ───────────────────────────────────────────────────────────────────────
    #               Aproximación lineal h = A+Bn
    # ───────────────────────────────────────────────────────────────────────

    # ──────────────────────────────────────────────────
    #           Aproximación numérica
    # ──────────────────────────────────────────────────
    def ajustar_h_en_funcion_de_n(self, V_min=-90, V_max=60, num=1000):
        V_vals = np.linspace(V_min, V_max, num)
        n_vals = self.n_inf(V_vals)
        h_vals = self.h_inf(V_vals)
        B, A = np.polyfit(n_vals, h_vals, 1) # Devuelve primero la pendiente y luego la ordenada
        self.A_hn = A
        self.B_hn = B
        return A, B
    
    # ──────────────────────────────────────────────────
    #          Ajuste dinámico de (n(t),h(t))
    # ──────────────────────────────────────────────────
        """
        Ajusta la relación dinámica
            h(t) = ell - mu*n(t)

        PARÁMETROS:

        descartar_transitorio : float o None
            Tiempo inicial que se descarta del análisis.

        t_min : float o None
            Límite temporal inferior adicional.

        t_max : float o None
            Límite temporal superior.

        graficar : bool
            Si True, grafica los datos, el ajuste lineal y los residuos.

        DEVUELVE:
        dict
            Resultados del ajuste y métricas de error.
        """
    def ajuste_dinamico_hn_Barrett(
        self,
        descartar_transitorio=0.0,
        t_min=None,
        t_max=None,
        graficar=True,
        guardar=False,
        ruta=CARPETA_IMAGENES,
        nombre_archivo="HHtoFHNBarrett_ajuste_hvsn_trayectoria_dinamica_C.pdf"
    ):
        self.verificar_simulacion()

        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        #          Construir máscara temporal
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        # Arreglo de valores [1,1,...]= [True,True, ...] con dtype=bool del tamaño de self.ts con .shape
        mascara_t = np.ones(self.ts.shape, dtype=bool)
        # Se emplea el operador &= para acumular las condiciones
        if descartar_transitorio is not None:
            mascara_t &= self.ts >= descartar_transitorio
        if t_min is not None:
            mascara_t &= self.ts >= t_min
        if t_max is not None:
            mascara_t &= self.ts <= t_max

        # Extracción de datos filtrados
        tiempos = self.ts[mascara_t]
        n_vals = self.ns[mascara_t]
        h_vals = self.hs[mascara_t]

        # Eliminar valores no finitos
        mascara_finita = (np.isfinite(tiempos) & np.isfinite(n_vals) & np.isfinite(h_vals))

        # Extraemos solamente los valores de nuestro interés y que no ocasiones errores
        tiempos = tiempos[mascara_finita]
        n_vals = n_vals[mascara_finita]
        h_vals = h_vals[mascara_finita]

        if len(n_vals) < 2: raise ValueError("No hay suficientes puntos para realizar el ajuste.")

        if np.allclose(n_vals, n_vals[0]):
            raise ValueError(
                "Los valores de n(t) son prácticamente constantes. "
                "No es posible determinar de manera confiable una pendiente."
            )

        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        #          Ajuste lineal h= A + Bn
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        B, A = np.polyfit(n_vals, h_vals, 1)
        # Forma empleada en la reducción: h = ell - mu*n
        ell = A
        mu = -B
        h_ajuste = ell - mu*n_vals
        residuos = h_vals - h_ajuste

        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        #            Métricas del ajuste
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        error_rmse = np.sqrt(np.mean(residuos**2))
        error_max = np.max(np.abs(residuos))
        ss_res = np.sum(residuos**2)
        ss_tot = np.sum((h_vals - np.mean(h_vals))**2)

        if ss_tot > 0:
            R2 = 1.0 - ss_res/ss_tot
        else:
            R2 = np.nan

        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        #                    Gráficas
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        if graficar:
            plt.figure(figsize=(8, 6))
            plt.plot(
                n_vals,
                h_vals,
                linestyle="-",
                linewidth=1,
                alpha=1,
                label=(
                    rf"$(n(t),h(t))$"
                )
            )
            n_recta = np.linspace(
                np.min(n_vals),
                np.max(n_vals),
                500
            )
            h_recta = ell - mu*n_recta
            plt.plot(
                n_recta,
                h_recta,
                "--",
                color="black",
                linewidth=2,
                label=(
                    rf"$h\approx "
                    rf"{ell:.3f}-{mu:.3f}n$"
                )
            )

            plt.xlabel(r"$n$")
            plt.ylabel(r"$h$")
            plt.title(
                r"Ajuste dinámico $h\approx\ell-\mu n$, "
                rf"con $C={self.GC}\ \mu\mathrm{{M}}$",
                fontsize=12
            )
            plt.grid(alpha=0.3)
            plt.legend(frameon=True, fancybox=False, edgecolor="black")
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            if guardar:
                if ruta is None:
                    ruta_completa = Path(nombre_archivo)
                else:
                    ruta_completa = Path(ruta) / nombre_archivo
                ruta_completa.parent.mkdir(parents=True,exist_ok=True)
                plt.savefig(ruta_completa, bbox_inches="tight", format="pdf")
            plt.show()

            # Gráfica de residuos respecto al tiempo.
            plt.figure(figsize=(8, 4))
            plt.plot(
                tiempos,
                residuos,
                color="black",
                linewidth=1.2
            )
            plt.axhline(
                0.0,
                linestyle="--",
                linewidth=1
            )

            plt.xlabel(r"$t$ [ms]")
            plt.ylabel(r"Residuo")
            plt.title(
                rf"Residuos del ajuste, "
                rf"$[\mathrm{{GC}}]={self.GC}\,\mu\mathrm{{M}}$"
            )
            plt.grid(alpha=0.3)
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            if guardar:
                nombre_archivo_2 = "HHtoFHNBarrett_ajuste_dinamico_hn_errores.pdf"
                if ruta is None:
                    ruta_completa = Path(nombre_archivo_2)
                else:
                    ruta_completa = Path(ruta) / nombre_archivo_2
                ruta_completa.parent.mkdir(parents=True,exist_ok=True)
                plt.savefig(ruta_completa, bbox_inches="tight", format="pdf")
            plt.show()

        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        #                   Resultados
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        resultado = {
            "GC": float(self.GC),
            "Iext": float(self.I0),
            "tiempo_inicio_estimulo": float(self.I0_ti),
            "tiempo_fin_estimulo": float(self.I0_tf),
            "t_sim": float(self.t_sim),
            "ell": float(ell),
            "mu": float(mu),
            "A": float(A),
            "B": float(B),
            "error_rmse": float(error_rmse),
            "error_max": float(error_max),
            "R2": float(R2),
            "num_puntos": int(len(n_vals)),
            "descartar_transitorio": descartar_transitorio,
            "t_min": t_min,
            "t_max": t_max,
            "tiempos": tiempos,
            "n_vals": n_vals,
            "h_vals": h_vals,
            "h_ajuste": h_ajuste,
            "residuos": residuos
        }

        self.resultado_ajuste_dinamico_hn = resultado

        return resultado

    # ──────────────────────────────────────────────────
    #     Ajuste dinámico para varias simulaciones
    # ──────────────────────────────────────────────────
        """
        Calcula ell([GC]) y mu([GC]) a partir de una colección de objetos
        HH_RK4_Barrett previamente simulados.

        PARÁMETROS
        ──────────
        simulaciones : iterable
            Objetos HH_RK4_Barrett previamente simulados.

        descartar_transitorio, t_min, t_max
            Intervalo temporal usado en cada ajuste.

        anclar_KK : bool
            Si True, construye
                ell_B([GC]) = 0.8 + ell([GC]) - ell(0),
                mu_B([GC]) = 1.0 + mu([GC]) - mu(0).

        graficar_ajustes_individuales : bool
            Grafica el ajuste de cada simulación.

        graficar_resumen : bool
            Grafica ell, mu y R^2 en función de [GC].

        guardar : bool
            Guarda las gráficas de resumen.
        """
    def barrer_ajuste_dinamico_hn_Barrett_GC(
        self,
        simulaciones,
        descartar_transitorio=0.0,
        t_min=None,
        t_max=None,
        anclar_KK=True,
        graficar_ajustes_individuales=False,
        graficar=True,
        guardar=False,
        ruta=CARPETA_IMAGENES
    ):
        simulaciones = list(simulaciones)
        if len(simulaciones) == 0:
            raise ValueError("Debes proporcionar al menos una simulación.")

        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        #          Analizar cada simulación
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        resultados = []
        for simulacion in simulaciones:
            if not isinstance(simulacion, HH_RK4_Barrett):
                raise TypeError("Todos los elementos deben ser objetos HH_RK4_Barrett.")

            simulacion.verificar_simulacion()

            resultado = simulacion.ajuste_dinamico_hn_Barrett(
                descartar_transitorio=descartar_transitorio,
                t_min=t_min,
                t_max=t_max,
                graficar=graficar_ajustes_individuales
            )
            resultados.append(resultado)

        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        #         Ordenar resultados respecto a GC
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──

        resultados.sort(key=lambda resultado: resultado["GC"])
        GC_arr = np.array([resultado["GC"] for resultado in resultados], dtype=float)
        ell_arr = np.array([resultado["ell"] for resultado in resultados], dtype=float)
        mu_arr = np.array([resultado["mu"] for resultado in resultados], dtype=float)
        RMSE_arr = np.array([resultado["error_rmse"] for resultado in resultados], dtype=float)
        R2_arr = np.array([resultado["R2"] for resultado in resultados], dtype=float)

        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        #         Anclaje respecto al caso GC=0
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        if anclar_KK:
            indices_cero = np.where(np.isclose(GC_arr, 0.0))[0]

            if len(indices_cero) == 0:
                raise ValueError(
                    "Para aplicar el anclaje de Krinsky--Kokoz debes "
                    "incluir una simulación con GC=0."
                )

            idx0 = indices_cero[0]
            ell_0 = ell_arr[idx0]
            mu_0 = mu_arr[idx0]

            ell_anclado = (0.8 + ell_arr - ell_0)
            mu_anclado = (1.0 + mu_arr - mu_0)

        else:
            ell_0 = None
            mu_0 = None
            ell_anclado = ell_arr.copy()
            mu_anclado = mu_arr.copy()

        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        #                    Gráficas
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        if graficar:
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            #                 Gráfica de ell
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            plt.figure(figsize=(8, 5))
            plt.plot(
                GC_arr,
                ell_arr,
                "o-",
                label=r"$\ell_{\mathrm{din}}(\mathrm{C})$"
            )
            if anclar_KK:
                plt.plot(
                    GC_arr,
                    ell_anclado,
                    "s--",
                    label=r"$\ell_\mathrm{B}(\mathrm{C})$"
                )
                plt.axhline(
                    0.8,
                    linestyle=":",
                    linewidth=1.5,
                    label=r"$\ell_\mathrm{B}(0)=0.8$"
                )
            plt.xlabel(r"$\mathrm{C}$ [$\mu$M]")
            plt.ylabel(r"$\ell$")
            plt.title(r"Coeficiente $\ell$ en función de $\mathrm{C}$")
            plt.grid(alpha=0.3)
            plt.legend(frameon=True, fancybox=False, edgecolor="black")
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            if guardar:
                nombre_archivo_1="HHtoFHNBarrett_ajuste_hvsn_ellGC.pdf"
                if ruta is None:
                    ruta_completa = Path(nombre_archivo_1)
                else:
                    ruta_completa = Path(ruta) / nombre_archivo_1
                ruta_completa.parent.mkdir(parents=True,exist_ok=True)
                plt.savefig(ruta_completa, bbox_inches="tight", format="pdf")
            plt.show()

            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            #                 Gráfica de mu
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            plt.figure(figsize=(8, 5))
            plt.plot(
                GC_arr,
                mu_arr,
                "o-",
                label=r"$\mu_{\mathrm{din}}(\mathrm{C})$"
            )
            if anclar_KK:
                plt.plot(
                    GC_arr,
                    mu_anclado,
                    "s--",
                    label=r"$\mu_\mathrm{B}(\mathrm{C})$"
                )
                plt.axhline(
                    1.0,
                    linestyle=":",
                    linewidth=1.5,
                    label=r"$\mu_\mathrm{B}(0)=1$"
                )
            plt.xlabel(r"$\mathrm{C}$ [$\mu$M]")
            plt.ylabel(r"$\mu$")
            plt.title(r"Coeficiente $\mu$ en función de $\mathrm{C}$")
            plt.grid(alpha=0.3)
            plt.legend(frameon=True, fancybox=False, edgecolor="black")
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            if guardar:
                nombre_archivo_2 = "HHtoFHNBarrett_ajuste_hvsn_muGC.pdf"
                if ruta is None:
                    ruta_completa = Path(nombre_archivo_2)
                else:
                    ruta_completa = Path(ruta) / nombre_archivo_2
                ruta_completa.parent.mkdir(parents=True,exist_ok=True)
                plt.savefig(ruta_completa, bbox_inches="tight", format="pdf")
            plt.show()

            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            #              Gráfica de errores
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            plt.figure(figsize=(8, 5))
            plt.plot(
                GC_arr,
                R2_arr,
                "o-",
                color="black",
                label=r"$R^2$"
            )
            plt.xlabel(r"$\mathrm{C}$ [$\mu$M]")
            plt.ylabel(r"$R^2$")
            plt.title(r"Calidad del ajuste en función de $\mathrm{C}$")
            plt.grid(alpha=0.3)
            plt.legend(frameon=True, fancybox=False, edgecolor="black")
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            if guardar:
                nombre_archivo_3 = "HHtoFHNBarrett_ajuste_hvsn_ellmu_errores.pdf"
                if ruta is None:
                    ruta_completa = Path(nombre_archivo_3)
                else:
                    ruta_completa = Path(ruta) / nombre_archivo_3
                ruta_completa.parent.mkdir(parents=True,exist_ok=True)
                plt.savefig(ruta_completa, bbox_inches="tight", format="pdf")
            plt.show()

        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        #              Resultados generales
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──

        resultado_global = {
            "GC_vals": GC_arr,
            "ell": ell_arr,
            "mu": mu_arr,
            "ell_anclado": ell_anclado,
            "mu_anclado": mu_anclado,
            "ell_0": ell_0,
            "mu_0": mu_0,
            "RMSE": RMSE_arr,
            "R2": R2_arr,
            "anclar_KK": anclar_KK,
            "simulaciones": simulaciones,
            "resultados_individuales": resultados
        }
        self.resultado_hn_Barrett_GC = resultado_global

        return resultado_global

    # ──────────────────────────────────────────────────
    #      Creación de varias simulaciones
    # ──────────────────────────────────────────────────
        """
        Crea una lista de objetos HH_RK4_Barrett para distintos valores
        de GC.

        Si simular=True, ejecuta simular_RK4() en cada objeto.
        """
    @classmethod
    def crear_barrido_GC(
        cls,
        GC_vals,
        V0,
        I_salto,
        t_sim,
        simular=True
    ):
        simulaciones = []
        for GC in GC_vals:
            simulacion = cls(V0=V0, I_salto=I_salto, t_sim=t_sim, GC=GC)
            if simular:
                simulacion.simular_RK4()
            simulaciones.append(simulacion)

        return simulaciones

    # ──────────────────────────────────────────────────
    #        Cálculo de la variable de saturación
    # ──────────────────────────────────────────────────
        """
        Calcula la variable de saturación
            s([GC]) = [GC]^k / ([GC]^k + C_semimax^k)
        """
    def s_GC(self, GC, k=1.0, C_semimax=1.0):
        GC = np.asarray(GC, dtype=float)
        return (GC**k) / (GC**k + C_semimax**k)

    # ──────────────────────────────────────────────────
    #      Ajuste explícito de ell y mu en s([GC])
    # ──────────────────────────────────────────────────
        """
        Ajusta las funciones ancladas
            ell_B([GC]) = 0.8 + alpha_1 s + alpha_2 s^2 + ... + alpha_p s^p
            mu_B([GC])  = 1.0 + beta_1 s + beta_2 s^2 + ... + beta_p s^p
        donde
            s = [GC]^k / ([GC]^k + C_semimax^k).

        Parámetros
        ----------
        resultado_GC : dict o None
            Diccionario producido por barrer_ajuste_dinamico_hn_Barrett_GC.
            Si se proporciona, usa
            resultado_GC["GC_vals"],
            resultado_GC["ell_anclado"],
            resultado_GC["mu_anclado"].

        GC_vals : array o None
            Valores de [GC]. Solo se usa si resultado_GC=None.

        ell_B_vals : array o None
            Valores anclados de ell_B. Solo se usa si resultado_GC=None.

        mu_B_vals : array o None
            Valores anclados de mu_B. Solo se usa si resultado_GC=None.

        grado : int
            Grado del polinomio en s. Se recomienda empezar con grado=1 o grado=2.

        k : float
            Exponente de Hill usado para definir s([GC]).

        C_semimax : float
            Concentración semimaximal usada para definir s([GC]).

        graficar : bool
            Si True, grafica los datos y las curvas ajustadas.

        Devuelve
        --------
        dict
            Diccionario con coeficientes alpha, beta, predicciones y métricas.
        """
    def ajustar_lmu_Barrett_en_s(
        self,
        resultado_GC=None,
        GC_vals=None,
        ell_B_vals=None,
        mu_B_vals=None,
        grado=2,
        k=1.0,
        C_semimax=1.0,
        graficar=True,
        guardar=True,
        ruta=CARPETA_IMAGENES
    ):
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        #       Verificación de los argumentos
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        if resultado_GC is not None:
            GC_vals = np.asarray(resultado_GC["GC_vals"], dtype=float)

            if "ell_anclado" in resultado_GC:
                ell_B_vals = np.asarray(resultado_GC["ell_anclado"], dtype=float)
            else:
                ell_B_vals = np.asarray(resultado_GC["ell"], dtype=float)

            if "mu_anclado" in resultado_GC:
                mu_B_vals = np.asarray(resultado_GC["mu_anclado"], dtype=float)
            else:
                mu_B_vals = np.asarray(resultado_GC["mu"], dtype=float)
        else:
            if GC_vals is None or ell_B_vals is None or mu_B_vals is None:
                raise ValueError("Debes proporcionar resultado_GC, o bien, GC_vals, ell_B_vals y mu_B_vals.")

            GC_vals = np.asarray(GC_vals, dtype=float)
            ell_B_vals = np.asarray(ell_B_vals, dtype=float)
            mu_B_vals = np.asarray(mu_B_vals, dtype=float)

        if grado < 1:
            raise ValueError("El grado debe ser al menos 1.")

        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        #            Variable de saturación
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        s_vals = self.s_GC(GC_vals, k=k, C_semimax=C_semimax)

        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        #             Ajuste numérico
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        # Matriz de diseño sin término independiente (evitamos el exponente 0, comenzamos en 1).
        # Esto fuerza automáticamente:
        # ell_B(0)=0.8 y mu_B(0)=1.
        # Se trata de una matriz [s, s^2, s^3, ..., s^n], con n=2
        X = np.column_stack([s_vals**j for j in range(1, grado + 1)])

        # Variables objetivo ancladas respecto al caso clásico.
        y_ell = ell_B_vals - 0.8
        y_mu = mu_B_vals - 1.0

        # Ajuste por mínimos cuadrados.
        # Los 4 valores que genera: Coeficientes, residuos, rango de la matriz, valores singulares.
        # Este método usa descomposición en valores singulares (SVD)
        alpha, _, _, _ = np.linalg.lstsq(X, y_ell, rcond=None)
        beta, _, _, _ = np.linalg.lstsq(X, y_mu, rcond=None)

        # Predicciones sobre los mismos puntos.
        ell_pred = 0.8 + X @ alpha
        mu_pred = 1.0 + X @ beta

        # Residuos.
        res_ell = ell_B_vals - ell_pred
        res_mu = mu_B_vals - mu_pred

        #              Métricas para ell.
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        RMSE_ell = np.sqrt(np.mean(res_ell**2))
        error_max_ell = np.max(np.abs(res_ell))

        ss_res_ell = np.sum(res_ell**2)
        ss_tot_ell = np.sum((ell_B_vals - np.mean(ell_B_vals))**2)

        if ss_tot_ell > 0:
            R2_ell = 1.0 - ss_res_ell/ss_tot_ell
        else:
            R2_ell = np.nan

        #               Métricas para mu.
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        RMSE_mu = np.sqrt(np.mean(res_mu**2))
        error_max_mu = np.max(np.abs(res_mu))

        ss_res_mu = np.sum(res_mu**2)
        ss_tot_mu = np.sum((mu_B_vals - np.mean(mu_B_vals))**2)

        if ss_tot_mu > 0:
            R2_mu = 1.0 - ss_res_mu/ss_tot_mu
        else:
            R2_mu = np.nan

        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        #                   Gráficas
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        if graficar:
            GC_min = np.min(GC_vals)
            GC_max = np.max(GC_vals)

            GC_fino = np.linspace(GC_min, GC_max, 500)
            s_fino = self.s_GC(GC_fino, k=k, C_semimax=C_semimax)
            X_fino = np.column_stack([s_fino**j for j in range(1, grado + 1)])
            ell_fino = 0.8 + X_fino @ alpha
            mu_fino = 1.0 + X_fino @ beta

            # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
            #            Gráfica de ajuste de ell
            plt.figure(figsize=(8, 5))
            plt.plot(
                GC_vals,
                ell_B_vals,
                "o",
                label=r"Datos $\ell_\mathrm{B}(\mathrm{C})$"
            )
            plt.plot(
                GC_fino,
                ell_fino,
                "-",
                linewidth=2,
                label=rf"Ajuste en $s$, grado {grado}"
            )
            plt.axhline(
                0.8,
                linestyle="--",
                linewidth=1,
                label=r"$\ell_B(0)=0.8$"
            )
            plt.xlabel(r"$\mathrm{C}\ [\mu\mathrm{M}]$")
            plt.ylabel(r"$\ell_\mathrm{B}$")
            plt.title(r"Ajuste explícito de $\ell_\mathrm{B}(\mathrm{C})$")
            plt.grid(alpha=0.3)
            plt.legend(frameon=True, fancybox=False, edgecolor="black")
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            if guardar:
                nombre_archivo_1=f"HHtoFHNBarrett_ajuste_hvsn_ellGC_explicito.pdf"
                if ruta is None:
                    ruta_completa = Path(nombre_archivo_1)
                else:
                    ruta_completa = Path(ruta) / nombre_archivo_1
                ruta_completa.parent.mkdir(parents=True,exist_ok=True)
                plt.savefig(ruta_completa, bbox_inches="tight", format="pdf")
            plt.show()

            # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
            #           Gráfica de ajuste de mu
            plt.figure(figsize=(8, 5))
            plt.plot(
                GC_vals,
                mu_B_vals,
                "o",
                label=r"Datos $\mu_\mathrm{B}(\mathrm{C})$"
            )
            plt.plot(
                GC_fino,
                mu_fino,
                "-",
                linewidth=2,
                label=rf"Ajuste en $s$, grado {grado}"
            )
            plt.axhline(
                1.0,
                linestyle="--",
                linewidth=1,
                label=r"$\mu_B(0)=1$"
            )
            plt.xlabel(r"$\mathrm{C}\ [\mu\mathrm{M}]$")
            plt.ylabel(r"$\mu_\mathrm{B}$")
            plt.title(r"Ajuste explícito de $\mu_\mathrm{B}(\mathrm{C})$")
            plt.grid(alpha=0.3)
            plt.legend(frameon=True, fancybox=False, edgecolor="black")

            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            if guardar:
                nombre_archivo_2="HHtoFHNBarrett_ajuste_hvsn_muGC_explicito.pdf"
                if ruta is None:
                    ruta_completa = Path(nombre_archivo_2)
                else:
                    ruta_completa = Path(ruta) / nombre_archivo_2
                ruta_completa.parent.mkdir(parents=True,exist_ok=True)
                plt.savefig(ruta_completa, bbox_inches="tight", format="pdf")
            plt.show()

            # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
            #             Gráfica de residuos
            plt.figure(figsize=(8, 4))
            plt.plot(
                GC_vals,
                res_ell,
                "o-",
                label=r"Residuo de $\ell_\mathrm{B}$"
            )
            plt.plot(
                GC_vals,
                res_mu,
                "s-",
                label=r"Residuo de $\mu_\mathrm{B}$"
            )
            plt.axhline(0,
                linestyle="--",
                linewidth=1
            )
            plt.xlabel(r"$\mathrm{C}\ [\mu\mathrm{M}]$")
            plt.ylabel(r"Residuo")
            plt.title(r"Residuos del ajuste en $s(\mathrm{C})$")
            plt.grid(alpha=0.3)
            plt.legend(frameon=True, fancybox=False, edgecolor="black")
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            if guardar:
                nombre_archivo_3=f"HHtoFHNBarrett_ajuste_hvsn_ellmu_explicito_errores.pdf"
                if ruta is None:
                    ruta_completa = Path(nombre_archivo_3)
                else:
                    ruta_completa = Path(ruta) / nombre_archivo_3
                ruta_completa.parent.mkdir(parents=True,exist_ok=True)
                plt.savefig(ruta_completa, bbox_inches="tight", format="pdf")
            plt.show()

        resultado = {
            "grado": grado,
            "k": k,
            "C_semimax": C_semimax,
            "GC_vals": GC_vals,
            "s_vals": s_vals,
            "ell_B_vals": ell_B_vals,
            "mu_B_vals": mu_B_vals,
            "alpha": alpha,
            "beta": beta,
            "ell_pred": ell_pred,
            "mu_pred": mu_pred,
            "res_ell": res_ell,
            "res_mu": res_mu,
            "RMSE_ell": RMSE_ell,
            "RMSE_mu": RMSE_mu,
            "error_max_ell": error_max_ell,
            "error_max_mu": error_max_mu,
            "R2_ell": R2_ell,
            "R2_mu": R2_mu
        }
        self.resultado_ajuste_lmu_s = resultado

        return resultado

    def evaluar_lmu_Barrett(
        self,
        GC,
        resultado_ajuste=None
    ):
        """
        Evalúa ell_B([GC]) y mu_B([GC]) usando el ajuste en s([GC]).

        Si resultado_ajuste=None, usa self.resultado_ajuste_lmu_s.
        """

        if resultado_ajuste is None:
            if not hasattr(self, "resultado_ajuste_lmu_s"):
                raise ValueError(
                    "Primero debes ejecutar ajustar_lmu_Barrett_en_s()."
                )

            resultado_ajuste = self.resultado_ajuste_lmu_s

        alpha = resultado_ajuste["alpha"]
        beta = resultado_ajuste["beta"]
        grado = resultado_ajuste["grado"]
        k = resultado_ajuste["k"]
        C_semimax = resultado_ajuste["C_semimax"]

        s = self.s_GC(
            GC,
            k=k,
            C_semimax=C_semimax
        )

        s = np.asarray(s, dtype=float)

        ell = 0.8
        mu = 1.0

        for j in range(1, grado + 1):
            ell = ell + alpha[j-1]*s**j
            mu = mu + beta[j-1]*s**j

        return ell, mu
    
    # Evalúa las funciones explícitas de ell_B y \mu_B calculadas
    def ell_mu_Barrett_explicitos(self, GC):
        """
        Evalúa las funciones explícitas ell_B([GC]) y mu_B([GC])
        obtenidas mediante el ajuste cuadrático en

            s([GC]) = [GC]/([GC] + 1).

        Devuelve
        --------
        ell_B, mu_B
        """

        GC = np.asarray(GC, dtype=float)

        s = GC / (GC + 1.0)

        ell_B = (
            0.8
            - 0.33017048*s
            + 0.08524228*s**2
        )

        mu_B = (
            1.0
            - 0.33671247*s
            + 0.12380761*s**2
        )

        return ell_B, mu_B
    
    def J_B_reducida(self, V, w, GC):
        """
        Calcula la corriente reducida

            J_C(V,w)

        definida por

            I_ext = J_C(V,w)

        después de usar las aproximaciones

            m = m_inf(V),
            h = ell_B([GC]) - w,
            n = w / mu_B([GC]).

        Parámetros
        ----------
        V : float o array
            Voltaje.

        w : float o array
            Variable de recuperación reducida.

        GC : float
            Concentración de glucocorticoides.

        Devuelve
        --------
        J : float o array
            Valor de J_B(V,w;[GC]).
        """

        ell_B, mu_B = self.ell_mu_Barrett_explicitos(GC)

        M = self.m_inf(V)**3

        INa_red = (
            self.gNa
            * M
            * (ell_B - w)
            * (V - self.ENa)
        )

        IK_red = (
            self.gK
            / (mu_B**4)
            * w**4
            * (V - self.EK)
        )

        IL = self.gL * (V - self.EL)

        J = INa_red + IK_red + IL

        return J

    # ───────────────────────────────────────────────────────────────────────
    #               Aproximación cúbica de la ceroclina
    # ───────────────────────────────────────────────────────────────────────
        """
        Grafica las ceroclinas de voltaje reducidas del modelo HH--Barrett:
            Iext = J_B(V, w; [GC])
        para distintos valores de [GC].

        Opcionalmente, grafica las trayectorias reducidas
            (V(t), w(t)),
        donde
            w(t) = mu_B([GC])*n(t),
        utilizando exclusivamente objetos HH_RK4_Barrett simulados
        previamente mediante simular_RK4().

        PARÁMETROS
        ----------
        GC_vals : array_like
            Valores de concentración para los cuales se calculan las
            ceroclinas.

        Iext : float
            Corriente externa usada para definir la ceroclina:

                J_B(V, w; [GC]) - Iext = 0.

        V_min, V_max : float
            Límites del eje de voltaje.

        w_min, w_max : float
            Límites del eje de la variable reducida w.

        num_V, num_w : int
            Resolución de la malla empleada para calcular las curvas de
            nivel.

        graficar_trayectorias : bool
            Si True, grafica las trayectorias contenidas en simulaciones.

        simulaciones : iterable o None
            Colección de objetos HH_RK4_Barrett simulados previamente.
            Es obligatoria cuando graficar_trayectorias=True.

        descartar_transitorio : float o None
            Tiempo inicial que se descarta de cada trayectoria.

        t_min, t_max : float o None
            Límites temporales adicionales para las trayectorias.

        guardar : bool
            Si True, guarda la figura.

        ruta : str o None
            Directorio donde se guardará la figura. Si es None, se usa la
            ruta predeterminada del proyecto.

        nombre_archivo : str
            Nombre del archivo PDF.

        DEVUELVE
        --------
        dict
            Diccionario con las mallas, las concentraciones, los contornos
            y los datos de las trayectorias graficadas.
        """
    def graficar_ceroclinas_Barrett_GC(
        self,
        GC_vals,
        Iext=0.0,
        V_min=-90,
        V_max=60,
        w_min=0.0,
        w_max=1.2,
        num_V=500,
        num_w=500,
        graficar_trayectorias=False,
        simulaciones=None,
        descartar_transitorio=0.0,
        t_min=None,
        t_max=None,
        guardar=False,
        ruta=CARPETA_IMAGENES,
        nombre_archivo="HHtoFHNBarrett_ceroV_valores_GC.pdf"
    ):
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        #             Preparar valores de GC
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        GC_vals = np.asarray(GC_vals, dtype=float)
        if GC_vals.ndim != 1: raise ValueError("GC_vals debe ser un arreglo unidimensional.")
        if len(GC_vals) == 0: raise ValueError("GC_vals debe contener al menos un valor.")
        if np.any(~np.isfinite(GC_vals)): raise ValueError("Todos los valores de GC_vals deben ser finitos.")
        if np.any(GC_vals < 0): raise ValueError("Las concentraciones de GC no pueden ser negativas.")
        if V_min >= V_max: raise ValueError("Debe cumplirse V_min < V_max.")
        if w_min >= w_max: raise ValueError("Debe cumplirse w_min < w_max.")
        if num_V < 2 or num_w < 2: raise ValueError("num_V y num_w deben ser mayores o iguales que 2.")

        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        # Preparar simulaciones, si se solicitan trayectorias
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        simulaciones_por_GC = {}
        if graficar_trayectorias:
            if simulaciones is None:
                raise ValueError(
                    "Cuando graficar_trayectorias=True debes proporcionar "
                    "la colección simulaciones."
                )
            simulaciones = list(simulaciones)
            if len(simulaciones) == 0:
                raise ValueError("La colección simulaciones está vacía.")

            for simulacion in simulaciones:
                if not isinstance(simulacion, HH_RK4_Barrett):
                    raise TypeError("Todos los elementos de simulaciones deben ser objetos HH_RK4_Barrett.")
                simulacion.verificar_simulacion()
                GC_sim = float(simulacion.GC)
                if GC_sim in simulaciones_por_GC:
                    raise ValueError(f"Hay más de una simulación con GC={GC_sim}.")
                simulaciones_por_GC[GC_sim] = simulacion

            # Verificar que exista una simulación para cada GC solicitado.
            GC_faltantes = []
            for GC in GC_vals:
                coincidencias = [
                    GC_sim
                    for GC_sim in simulaciones_por_GC
                    if np.isclose(GC_sim, GC)
                ]
                if len(coincidencias) == 0:
                    GC_faltantes.append(GC)

            if GC_faltantes:
                raise ValueError(
                    "No se encontraron simulaciones para los siguientes "
                    f"valores de GC: {GC_faltantes}."
                )

        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        #                Construir la malla
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        V_vals = np.linspace(V_min, V_max, num_V)
        w_vals = np.linspace(w_min, w_max, num_w)
        VV, WW = np.meshgrid( V_vals, w_vals)

        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        #               Crear figura
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──

        fig, ax = plt.subplots(figsize=(9, 6))
        colores = plt.cm.viridis(np.linspace(0, 1, len(GC_vals)))
        contornos = {}
        trayectorias = {}

        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        #           Ceroclinas y trayectorias
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        for i, GC in enumerate(GC_vals):
            color = colores[i]

            # Corriente reducida evaluada en la malla
            JJ = self.J_B_reducida(VV, WW, GC)
            nivel = JJ - Iext

            # Ceroclina de voltaje
            contorno = ax.contour(
                VV,
                WW,
                nivel,
                levels=[0.0],
                colors=[color],
                linewidths=2
            )
            contornos[float(GC)] = contorno

            ax.plot(
                [],
                [],
                color=color,
                linewidth=2,
                label=(rf"$\mathrm{{C}}={GC:g}\,\mu\mathrm{{M}}$")
            )

            # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
            #         Graficación de trayectorias
            # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
            if graficar_trayectorias:
                # Buscar el valor almacenado que coincide con GC.
                GC_encontrado = next(
                    GC_sim
                    for GC_sim in simulaciones_por_GC
                    if np.isclose(GC_sim, GC)
                )
                simulacion = simulaciones_por_GC[GC_encontrado]

                mascara_t = np.ones(simulacion.ts.shape, dtype=bool)

                if descartar_transitorio is not None:
                    mascara_t &= (simulacion.ts >= descartar_transitorio)
                if t_min is not None:
                    mascara_t &= (simulacion.ts >= t_min)
                if t_max is not None:
                    mascara_t &= (simulacion.ts <= t_max)

                tiempos = simulacion.ts[mascara_t]
                Vs_tray = simulacion.Vs[mascara_t]
                ns_tray = simulacion.ns[mascara_t]

                mascara_finita = (np.isfinite(tiempos) & np.isfinite(Vs_tray) & np.isfinite(ns_tray))

                tiempos = tiempos[mascara_finita]
                Vs_tray = Vs_tray[mascara_finita]
                ns_tray = ns_tray[mascara_finita]

                if len(tiempos) == 0:
                    raise ValueError(
                        f"No quedaron puntos para la trayectoria con GC={GC} "
                        "después de aplicar el intervalo temporal."
                    )

                # Transformación reducida:
                #     w = mu_B(GC)*n.
                _, mu_B = self.ell_mu_Barrett_explicitos(GC)

                ws_tray = mu_B * ns_tray

                ax.plot(
                    Vs_tray,
                    ws_tray,
                    "--",
                    color=color,
                    linewidth=1.3,
                    alpha=0.85,
                    label=(
                        rf"Trayectoria, "
                        rf"$[\mathrm{{GC}}]={GC:g}\,\mu\mathrm{{M}}$"
                    )
                )

                trayectorias[float(GC)] = {
                    "simulacion": simulacion,
                    "t": tiempos,
                    "V": Vs_tray,
                    "n": ns_tray,
                    "w": ws_tray,
                    "mu_B": float(mu_B)
                }

        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        #            Configuración de la figura
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        ax.set_xlabel(r"$V$ [mV]")
        ax.set_ylabel(r"$w$")
        ax.set_title(
            rf"Ceroclinas reducidas de voltaje, con "
            rf"$I_{{\mathrm{{ext}}}}={Iext:g}\ \mu$A",
            fontsize=15
        )
        ax.set_xlim(V_min, V_max)
        ax.set_ylim(w_min, w_max)
        ax.grid(alpha=0.3)
        ax.legend(frameon=True, fancybox=False, edgecolor="black")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Guardar figura
        # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
        if guardar:
            if ruta is None:
                ruta_completa = Path(nombre_archivo)
            else:
                ruta_completa = Path(ruta) / nombre_archivo
            ruta_completa.parent.mkdir(parents=True,exist_ok=True)
            plt.savefig(ruta_completa, bbox_inches="tight", format="pdf")
        plt.show()

        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        #                   Resultados
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        resultado = {
            "GC_vals": GC_vals,
            "Iext": float(Iext),
            "V_vals": V_vals,
            "w_vals": w_vals,
            "VV": VV,
            "WW": WW,
            "contornos": contornos,
            "trayectorias": trayectorias,
            "graficar_trayectorias": graficar_trayectorias,
            "descartar_transitorio": descartar_transitorio,
            "t_min": t_min,
            "t_max": t_max,
            "figura": fig,
            "ejes": ax,
            "ruta_nombre": ruta_completa
        }

        self.resultado_ceroclinas_Barrett_GC = resultado

        return resultado
    
    # ─── Corriente iónica reducida J(V,n) para HH-Barrett ──────────────
    def J_reducida_Barrett(self, V, n, A=None, B=None, V_min_ajuste=-90, V_max_ajuste=60):
        if A is None or B is None:
            A, B = self.ajustar_h_en_funcion_de_n(V_min=V_min_ajuste, V_max=V_max_ajuste)

        h_red = A + B*n
        INa = self.gNa*(self.m_inf(V)**3)*h_red*(V - self.ENa)
        IK  = self.gK*(n**4)*(V - self.EK)
        IL  = self.gL*(V - self.EL)

        return INa + IK + IL

    # ───────────────────────────────────────────────────────────────────────
    #                   Fórmulas de derivadas centradas
    # ───────────────────────────────────────────────────────────────────────

    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    #              Primera derivada
    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    def derivada_centrada(self, f, x, h=1e-4):
        return (f(x + h) - f(x - h))/(2*h)

    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    #              Segunda derivada
    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    def segunda_derivada_centrada(self, f, x, h=1e-3):
        return (f(x + h) - 2*f(x) + f(x - h))/(h**2)

    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    #              Tercera derivada
    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──        
    def tercera_derivada_centrada(self, f, x, h=1e-2):
        return (
            f(x + 2*h)
            - 2*f(x + h)
            + 2*f(x - h)
            - f(x - 2*h)
        )/(2*h**3)

    # ───────────────────────────────────────────────────────────────────────
    #                   Cálculo numérico de derivadas
    # ───────────────────────────────────────────────────────────────────────
    
    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    #            Función M(V)=m_\infty^3(V)
    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    def M_Barrett(self, V):
        return self.m_inf(V)**3

    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    #         Cálculo de M'(V), M''(V), M'''(V)
    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    def M_derivadas_Barrett(self, V):
        f = self.M_Barrett
        M0 = f(V)
        M1 = self.derivada_centrada(f, V, h=1e-4)
        M2 = self.segunda_derivada_centrada(f, V, h=1e-3)
        M3 = self.tercera_derivada_centrada(f, V, h=1e-2)
        return M0, M1, M2, M3

    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    #              Derivadas de F_c(V,w)
    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        """
        Calcula las derivadas relevantes de
            F_B(V,w;[GC]) = (Iext - J_B(V,w;[GC]))/Cm
        en el punto (V,w).

        Devuelve:
            F, F_V, F_VV, F_VVV, F_w
        """
    def derivadas_F_Barrett(self, V, w, GC, Iext=0.0):
        ell_B, mu_B = self.ell_mu_Barrett_explicitos(GC)
        M0, M1, M2, M3 = self.M_derivadas_Barrett(V)
        J = self.J_B_reducida(V, w, GC)
        F = (Iext - J)/self.Cm

        F_V = (1/self.Cm)*(
            - self.gNa * (ell_B - w) * (M1*(V - self.ENa) + M0)
            - (self.gK/(mu_B**4)) * w**4
            - self.gL
        )

        F_VV = (
            -self.gNa/self.Cm
            *(ell_B - w)
            *(M2*(V - self.ENa) + 2*M1)
        )

        F_VVV = (
            -self.gNa/self.Cm
            *(ell_B - w)
            *(M3*(V - self.ENa) + 3*M2)
        )

        F_w = (1/self.Cm)*(
            self.gNa * M0 * (V - self.ENa)
            - (4*self.gK/(mu_B**4)) * (V - self.EK) * w**3
        )

        return F, F_V, F_VV, F_VVV, F_w

    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    #               Método de bisección
    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        """
        Método de bisección para encontrar una raíz de f en [a,b].
        Requiere que f(a) y f(b) tengan signos opuestos.
        """
    def biseccion_Barrett(self, f, a, b, tol=1e-8, max_iter=100):
        fa = f(a)
        fb = f(b)
        if not np.isfinite(fa) or not np.isfinite(fb):
            raise ValueError("La función no es finita en los extremos del intervalo.")
        if fa*fb > 0:
            raise ValueError("No hay cambio de signo en el intervalo dado.")

        for _ in range(max_iter):
            c = 0.5*(a + b)
            fc = f(c)
            if abs(fc) < tol or abs(b - a) < tol:
                return c
            if fa*fc < 0:
                b = c
                fb = fc
            else:
                a = c
                fa = fc

        return 0.5*(a + b)

    # ───────────────────────────────────────────────────────────────────────
    #                  Cálculo de escalas de normalización
    # ───────────────────────────────────────────────────────────────────────
        """
        Calcula:

            V^*,
            w^*,
            Delta V_amp([GC]),
            A_B([GC])

        para la reducción cúbica del modelo HH-Barrett.

        El punto (V^*,w^*) se determina mediante:

            F_B(V^*,w^*;[GC]) = 0,
            F_VV^B(V^*,w^*;[GC]) = 0.

        Como F_VV^B tiene la forma

            F_VV^B = -(gNa/Cm)(ell_B-w)[M''(V)(V-ENa)+2M'(V)],

        se busca primero la raíz de

            H(V)=M''(V)(V-ENa)+2M'(V),

        y luego se calcula w^* imponiendo

            J_B(V^*,w^*;[GC]) = Iext.
        """
    def calcular_escalas_cubica_Barrett(
        self,
        GC,
        Iext=0.0,
        V_min=-90,
        V_max=60,
        w_min=0.0,
        w_max=1.2,
        num_V=3000,
        num_w=3000,
        V_objetivo=-40.0,
        graficar=False
    ):
        ell_B, mu_B = self.ell_mu_Barrett_explicitos(GC)

        # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
        #  Buscar V^* resolviendo H(V)=0
        # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
        def H(V):
            _, M1, M2, _ = self.M_derivadas_Barrett(V)
            return M2*(V - self.ENa) + 2*M1

        V_grid = np.linspace(V_min, V_max, num_V)
        H_vals = np.array([H(V) for V in V_grid])
        indices = [] # Para agregasr los valores de V tales que H(V)=0
        for i in range(len(V_grid)-1):
            if np.isfinite(H_vals[i]) and np.isfinite(H_vals[i+1]): # Evitar errores de división por cero
                # Se detecta una raíz exacta
                if H_vals[i] == 0:
                    indices.append((V_grid[i], V_grid[i]))
                # Se detecta cambio de signo entre dos valores
                elif H_vals[i]*H_vals[i+1] < 0:
                    indices.append((V_grid[i], V_grid[i+1]))

        if len(indices) == 0:
            raise ValueError(
                "No se encontró cambio de signo para H(V)."
                "Amplía el intervalo de V o revisa las derivadas numéricas."
            )

        # Elegimos la raíz más cercana a V_objetivo.
        raices_V = []
        for a, b in indices:
            # Si el inicio y el final del intervalo son iguales, se toma esa raíz
            if a == b:
                raiz = a
            # Si el cambio de signo ocurre en un intervalo no degenerado, se aplica bisección
            else:
                raiz = self.biseccion_Barrett(H, a, b)
            raices_V.append(raiz)

        raices_V = np.array(raices_V)
        idx = np.argmin(np.abs(raices_V - V_objetivo))
        V_star = raices_V[idx]

        # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
        #  Calcular w^* imponiendo J_B(V^*,w;GC)=Iext
        # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
        def G_w(w):
            return self.J_B_reducida(V_star, w, GC) - Iext

        w_grid = np.linspace(w_min, w_max, num_w)
        G_vals = np.array([G_w(w) for w in w_grid])

        # Proceso idéntico al apartado anterior sobre V^*
        indices_w = []
        for i in range(len(w_grid)-1):
            if np.isfinite(G_vals[i]) and np.isfinite(G_vals[i+1]):
                if G_vals[i] == 0:
                    indices_w.append((w_grid[i], w_grid[i]))
                elif G_vals[i]*G_vals[i+1] < 0:
                    indices_w.append((w_grid[i], w_grid[i+1]))

        if len(indices_w) == 0:
            raise ValueError(
                "No se encontró w^* sobre la ceroclina para el V^* calculado. "
                "Amplía el intervalo de w o cambia Iext."
            )

        # Elegimos la raíz de w más cercana a la nulclina de recuperación
        # solo como criterio geométrico de selección.
        w_referencia = mu_B*self.n_inf(V_star)

        raices_w = []
        for a, b in indices_w:
            if a == b:
                raiz = a
            else:
                raiz = self.biseccion_Barrett(G_w, a, b)

            raices_w.append(raiz)

        raices_w = np.array(raices_w)

        idx_w = np.argmin(np.abs(raices_w - w_referencia))
        w_star = raices_w[idx_w]

        # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
        #  Calculo numérico de las derivadas en (V^*,w^*)
        # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
        F, F_V, F_VV, F_VVV, F_w = self.derivadas_F_Barrett(
            V_star,
            w_star,
            GC,
            Iext=Iext
        )

        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        #             Calculo de Delta V_amp
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        radicando = -2*F_V/F_VVV
        if radicando <= 0:
            raise ValueError(
                "El radicando de Delta V_amp no es positivo. "
                f"radicando = {radicando}. Revisa el punto de expansión."
            )
        DeltaV_amp = np.sqrt(radicando)

        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        #                Calculo de A_B
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        if abs(F_w) < 1e-12:
            raise ValueError(
                "F_w es demasiado pequeño. No se puede definir A_B de forma estable."
            )
        A_B = -(F_V*DeltaV_amp)/F_w

        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        #                  Resultados
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        resultado = {
            "GC": GC,
            "Iext": Iext,
            "ell_B": ell_B,
            "mu_B": mu_B,
            "V_star": V_star,
            "w_star": w_star,
            "DeltaV_amp": DeltaV_amp,
            "A_B": A_B,
            "F": F,
            "F_V": F_V,
            "F_VV": F_VV,
            "F_VVV": F_VVV,
            "F_w": F_w,
            "radicando": radicando,
            "raices_V": raices_V,
            "raices_w": raices_w,
            "w_referencia": w_referencia
        }

        # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
        #                   Gráficas
        # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
        if graficar:
            V_vals = np.linspace(V_min, V_max, 500)
            w_vals = np.linspace(w_min, w_max, 500)
            VV, WW = np.meshgrid(V_vals, w_vals)
            JJ = self.J_B_reducida(VV, WW, GC)

            plt.figure(figsize=(8, 6))
            plt.contour(
                VV,
                WW,
                JJ - Iext,
                levels=[0],
                colors=["black"],
                linewidths=2
            )
            plt.plot(
                V_star,
                w_star,
                "o",
                markersize=8,
                label=rf"$(V^*,w^*)=({V_star:.2f},{w_star:.3f})$"
            )
            plt.xlabel(r"$V$ (mV)")
            plt.ylabel(r"$w$")
            plt.title(rf"Punto de expansión para $[\mathrm{{GC}}]={GC}$")
            plt.grid(alpha=0.3)
            plt.legend(frameon=True, fancybox=False, edgecolor="black")
            plt.show()

        return resultado

    # ───────────────────────────────────────────────────────────────────────
    #      Cálculo de parámetros reducidos para varios valores de [GC]
    # ───────────────────────────────────────────────────────────────────────
    def barrer_escalas_cubica_Barrett_GC(
        self,
        GC_vals,
        Iext=0.0,
        V_min=-90,
        V_max=60,
        w_min=0.0,
        w_max=1.2,
        num_V=3000,
        num_w=3000,
        V_objetivo=-40.0,
        graficar_individual=False
    ):
        resultados = []

        for GC in GC_vals:
            r = self.calcular_escalas_cubica_Barrett(
                GC=GC,
                Iext=Iext,
                V_min=V_min,
                V_max=V_max,
                w_min=w_min,
                w_max=w_max,
                num_V=num_V,
                num_w=num_w,
                V_objetivo=V_objetivo,
                graficar=graficar_individual
            )

            resultados.append(r)

        GC_arr = np.array([r["GC"] for r in resultados])
        V_star_arr = np.array([r["V_star"] for r in resultados])
        w_star_arr = np.array([r["w_star"] for r in resultados])
        DeltaV_amp_arr = np.array([r["DeltaV_amp"] for r in resultados])
        A_B_arr = np.array([r["A_B"] for r in resultados])

        resultado_global = {
            "GC_vals": GC_arr,
            "V_star": V_star_arr,
            "w_star": w_star_arr,
            "DeltaV_amp": DeltaV_amp_arr,
            "A_B": A_B_arr,
            "resultados_individuales": resultados
        }
        self.resultado_escalas_cubica_Barrett = resultado_global

        return resultado_global
    
    # ───────────────────────────────────────────────────────────────────────
    #                   Funciones de evaluación
    # ───────────────────────────────────────────────────────────────────────
    
    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    #           Evaluación de Delta V(GC)
    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    def delta_V_eval(self, GC):
        delta_V_max = 14.0
        k = 1.0
        C_semimax = 1.0

        GC = np.asarray(GC, dtype=float)

        return delta_V_max*(GC**k)/(GC**k + C_semimax**k)

    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    #         Evaluación de n_inf^C(V)
    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    def n_inf_eval(self, V, GC):
        V_eff = V - self.delta_V_eval(GC)
        return self.alpha_n(V_eff)/(self.alpha_n(V_eff) + self.beta_n(V_eff))

    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    #         Evaluación de tau_n^C(V)
    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    def tau_n_eval(self, V, GC):
        V_eff = V - self.delta_V_eval(GC)
        return 1.0/(self.alpha_n(V_eff) + self.beta_n(V_eff))


    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
    #         Evaluación de dn_inf^C/dV(V)
    # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        """
        Calcula la derivada parcial de n_inf respecto a V:
            dn_inf^C/dV (V)
        usando diferencia centrada.
        """
    def dn_inf_dV_eval(self, V, GC, h=1e-4):
        return (self.n_inf_eval(V + h, GC) -
                self.n_inf_eval(V - h, GC))/(2*h)

    # ───────────────────────────────────────────────────────────────────────
    #         Calcular parámetros a([GC]), b([GC]), eps([GC])
    # ───────────────────────────────────────────────────────────────────────
        """
        Calcula los parámetros reducidos del modelo FHN-Barrett:

            a([GC]), b([GC]), epsilon([GC])

        usando las cantidades previamente calculadas:

            V^*([GC]),
            w^*([GC]),
            Delta V_amp([GC]),
            A_B([GC]).

        Devuelve
        --------
        dict
            Diccionario con GC, a, b, epsilon, tau_n, tau_V y cantidades intermedias.
        """    
    def calcular_parametros_FHN_Barrett(
        self,
        resultado_escalas=None,
        GC_vals=None,
        Iext=0.0,
        V_min=-90,
        V_max=60,
        w_min=0.0,
        w_max=1.2,
        num_V=3000,
        num_w=3000,
        V_objetivo=-40.0,
        graficar=False,
        guardar=False,
        ruta=CARPETA_IMAGENES
    ):
        if resultado_escalas is None:
            if GC_vals is None:
                raise ValueError("Debes proporcionar resultado_escalas o una lista GC_vals.")

            resultado_escalas = self.barrer_escalas_cubica_Barrett_GC(
                GC_vals=GC_vals,
                Iext=Iext,
                V_min=V_min,
                V_max=V_max,
                w_min=w_min,
                w_max=w_max,
                num_V=num_V,
                num_w=num_w,
                V_objetivo=V_objetivo,
                graficar_individual=False
            )

        GC_arr = np.asarray(resultado_escalas["GC_vals"], dtype=float)
        V_star_arr = np.asarray(resultado_escalas["V_star"], dtype=float)
        w_star_arr = np.asarray(resultado_escalas["w_star"], dtype=float)
        DeltaV_amp_arr = np.asarray(resultado_escalas["DeltaV_amp"], dtype=float)
        A_B_arr = np.asarray(resultado_escalas["A_B"], dtype=float)

        a_arr = []
        b_arr = []
        epsilon_arr = []
        tau_n_arr = []
        tau_V_arr = []
        ninf_arr = []
        dninf_dV_arr = []
        ell_arr = []
        mu_arr = []
        F_V_arr = []

        for GC, V_star, w_star, DeltaV_amp, A_B in zip(
            GC_arr,
            V_star_arr,
            w_star_arr,
            DeltaV_amp_arr,
            A_B_arr
        ):
            ell_B, mu_B   = self.ell_mu_Barrett_explicitos(GC)
            ninf_star     = self.n_inf_eval(V_star, GC)
            dninf_dV_star = self.dn_inf_dV_eval(V_star, GC, h=1e-4)
            tau_n_star    = self.tau_n_eval(V_star, GC)

            # Derivadas de F_B en el punto de expansión.
            F, F_V, F_VV, F_VVV, F_w = self.derivadas_F_Barrett(
                V_star,
                w_star,
                GC,
                Iext=Iext
            )

            # Escala temporal rápida.
            # Se toma: tau_V = 1/F_V.
            if F_V <= 0:
                raise ValueError(
                    f"F_V no es positivo para GC={GC}. "
                    f"F_V={F_V}. Revisa la convención de signos."
                )

            tau_V = 1.0/F_V

            denominador = mu_B * dninf_dV_star * DeltaV_amp

            if abs(denominador) < 1e-12:
                raise ValueError(
                    f"Denominador demasiado pequeño para GC={GC}. "
                    "No se pueden calcular a y b de forma estable."
                )

            b = A_B/denominador

            a = -(
                mu_B*ninf_star - w_star
            )/denominador

            epsilon = tau_V/(tau_n_star*b)

            ell_arr.append(ell_B)
            mu_arr.append(mu_B)
            ninf_arr.append(ninf_star)
            dninf_dV_arr.append(dninf_dV_star)
            tau_n_arr.append(tau_n_star)
            tau_V_arr.append(tau_V)
            F_V_arr.append(F_V)
            a_arr.append(a)
            b_arr.append(b)
            epsilon_arr.append(epsilon)

        resultado = {
            "GC_vals": GC_arr,
            "ell_B": np.array(ell_arr),
            "mu_B": np.array(mu_arr),
            "V_star": V_star_arr,
            "w_star": w_star_arr,
            "DeltaV_amp": DeltaV_amp_arr,
            "A_B": A_B_arr,
            "n_inf_star": np.array(ninf_arr),
            "dn_inf_dV_star": np.array(dninf_dV_arr),
            "tau_n_star": np.array(tau_n_arr),
            "tau_V": np.array(tau_V_arr),
            "F_V": np.array(F_V_arr),
            "a": np.array(a_arr),
            "b": np.array(b_arr),
            "epsilon": np.array(epsilon_arr)
        }

        self.resultado_parametros_FHN_Barrett = resultado

        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        #            Crear y guardar figuras
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        if graficar:
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            #               Coeficiente a(C)
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            plt.figure(figsize=(8, 5))
            plt.plot(GC_arr, resultado["a"], "o-", label=r"$a(\mathrm{GC})$")
            plt.xlabel(r"$\mathrm{C}\ [\mu\mathrm{M}]$")
            plt.ylabel(r"$a$")
            plt.title(r"Parámetro $a(\mathrm{C})$")
            plt.grid(alpha=0.3)
            plt.legend(frameon=True, fancybox=False, edgecolor="black")
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            if guardar:
                nombre_archivo_1="HHtoFHNBarrett_coeficienteFHNB_a_C.pdf"
                if ruta is None:
                    ruta_completa = Path(nombre_archivo_1)
                else:
                    ruta_completa = Path(ruta) / nombre_archivo_1
                ruta_completa.parent.mkdir(parents=True,exist_ok=True)
                plt.savefig(ruta_completa, bbox_inches="tight", format="pdf")
            plt.show()

            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            #               Coeficiente b(C)
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            plt.figure(figsize=(8, 5))
            plt.plot(GC_arr, resultado["b"], "o-", label=r"$b(\mathrm{C})$")
            plt.xlabel(r"$\mathrm{C}\ [\mu\mathrm{M}]$")
            plt.ylabel(r"$b$")
            plt.title(r"Parámetro $b(\mathrm{C})$")
            plt.grid(alpha=0.3)
            plt.legend(frameon=True, fancybox=False, edgecolor="black")
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            if guardar:
                nombre_archivo_2=f"HHtoFHNBarrett_coeficienteFHNB_b_C.pdf"
                if ruta is None:
                    ruta_completa = Path(nombre_archivo_2)
                else:
                    ruta_completa = Path(ruta) / nombre_archivo_2
                ruta_completa.parent.mkdir(parents=True,exist_ok=True)
                plt.savefig(ruta_completa, bbox_inches="tight", format="pdf")
            plt.show()

            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            #               Coeficiente eps(C)
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            plt.figure(figsize=(8, 5))
            plt.plot(
                GC_arr,
                resultado["epsilon"],
                "o-",
                label=r"$\varepsilon(\mathrm{C})$"
            )
            plt.xlabel(r"$\mathrm{C}\ [\mu\mathrm{M}]$")
            plt.ylabel(r"$\varepsilon$")
            plt.title(r"Parámetro $\varepsilon(\mathrm{C})$")
            plt.grid(alpha=0.3)
            plt.legend(frameon=True, fancybox=False, edgecolor="black")
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            if guardar:
                nombre_archivo_3=f"HHtoFHNBarrett_coeficienteFHNB_eps_C.pdf"
                if ruta is None:
                    ruta_completa = Path(nombre_archivo_3)
                else:
                    ruta_completa = Path(ruta) / nombre_archivo_3
                ruta_completa.parent.mkdir(parents=True,exist_ok=True)
                plt.savefig(ruta_completa, bbox_inches="tight", format="pdf")
            plt.show()

        return resultado

    # ────────────────────────────────────────────────────────────────────────
    #         Ajuste explícito de a([GC]). b([GC]) y varepsilon([GC])
    # ────────────────────────────────────────────────────────────────────────
        """
        Ajusta los parámetros reducidos del modelo FHN-Barrett como funciones
        polinómicas de la variable de saturación

            s([GC]) = [GC]^k / ([GC]^k + C_semimax^k).

        Se ajustan expresiones de la forma:

            a([GC]) = a0 + alpha_1 s + alpha_2 s^2 + ... + alpha_p s^p

            b([GC]) = b0 + beta_1 s + beta_2 s^2 + ... + beta_p s^p

            epsilon([GC]) = epsilon0 + gamma_1 s + gamma_2 s^2 + ... + gamma_p s^p

        donde a0, b0 y epsilon0 son los valores calculados para [GC]=0.

        Parámetros
        ----------
        resultado_parametros : dict o None
            Diccionario producido por calcular_parametros_FHN_Barrett.
            Si se proporciona, usa resultado_parametros["GC_vals"],
            resultado_parametros["a"], resultado_parametros["b"] y
            resultado_parametros["epsilon"].

        GC_vals : array o None
            Valores de [GC]. Solo se usa si resultado_parametros=None.

        a_vals, b_vals, epsilon_vals : array o None
            Valores numéricos de a, b y epsilon. Solo se usan si
            resultado_parametros=None.

        grado : int
            Grado del polinomio en s. Se recomienda grado=1 o grado=2.

        k : float
            Exponente de Hill.

        C_semimax : float
            Concentración semimaximal.

        graficar : bool
            Si True, grafica los datos, los ajustes y los residuos.

        Devuelve
        --------
        dict
            Diccionario con coeficientes, predicciones y métricas.
        """
    def ajustar_parametros_FHN_Barrett_en_s(
        self,
        resultado_parametros=None,
        GC_vals=None,
        a_vals=None,
        b_vals=None,
        epsilon_vals=None,
        grado=2,
        k=1.0,
        C_semimax=1.0,
        graficar=True,
        guardar=False,
        ruta=CARPETA_IMAGENES
    ):
        if resultado_parametros is not None:

            GC_vals = np.asarray(resultado_parametros["GC_vals"], dtype=float)
            a_vals = np.asarray(resultado_parametros["a"], dtype=float)
            b_vals = np.asarray(resultado_parametros["b"], dtype=float)
            epsilon_vals = np.asarray(resultado_parametros["epsilon"], dtype=float)

        else:

            if (
                GC_vals is None
                or a_vals is None
                or b_vals is None
                or epsilon_vals is None
            ):
                raise ValueError(
                    "Debes proporcionar resultado_parametros o bien "
                    "GC_vals, a_vals, b_vals y epsilon_vals."
                )

            GC_vals = np.asarray(GC_vals, dtype=float)
            a_vals = np.asarray(a_vals, dtype=float)
            b_vals = np.asarray(b_vals, dtype=float)
            epsilon_vals = np.asarray(epsilon_vals, dtype=float)

        if grado < 1:
            raise ValueError("El grado debe ser al menos 1.")

        # Variable de saturación.
        s_vals = (GC_vals**k)/(GC_vals**k + C_semimax**k)

        # Buscamos el índice del valor basal [GC]=0.
        if 0.0 in GC_vals:
            idx0 = np.where(GC_vals == 0.0)[0][0]
        else:
            raise ValueError(
                "Para realizar el ajuste anclado se necesita incluir GC=0 en GC_vals."
            )

        a0 = a_vals[idx0]
        b0 = b_vals[idx0]
        epsilon0 = epsilon_vals[idx0]

        # Matriz de diseño sin término independiente.
        # Esto fuerza que, cuando s=0:
        # a(0)=a0, b(0)=b0, epsilon(0)=epsilon0.
        X = np.column_stack([
            s_vals**j for j in range(1, grado + 1)
        ])

        y_a = a_vals - a0
        y_b = b_vals - b0
        y_epsilon = epsilon_vals - epsilon0

        # Ajuste por mínimos cuadrados.
        coef_a, _, _, _ = np.linalg.lstsq(X, y_a, rcond=None)
        coef_b, _, _, _ = np.linalg.lstsq(X, y_b, rcond=None)
        coef_epsilon, _, _, _ = np.linalg.lstsq(X, y_epsilon, rcond=None)

        # Predicciones.
        a_pred = a0 + X @ coef_a
        b_pred = b0 + X @ coef_b
        epsilon_pred = epsilon0 + X @ coef_epsilon

        # Residuos.
        res_a = a_vals - a_pred
        res_b = b_vals - b_pred
        res_epsilon = epsilon_vals - epsilon_pred

        # Métricas.
        def metricas(y, y_pred):
            res = y - y_pred
            rmse = np.sqrt(np.mean(res**2))
            error_max = np.max(np.abs(res))

            ss_res = np.sum(res**2)
            ss_tot = np.sum((y - np.mean(y))**2)

            if ss_tot > 0:
                R2 = 1.0 - ss_res/ss_tot
            else:
                R2 = np.nan

            return rmse, error_max, R2

        RMSE_a, error_max_a, R2_a = metricas(a_vals, a_pred)
        RMSE_b, error_max_b, R2_b = metricas(b_vals, b_pred)
        RMSE_epsilon, error_max_epsilon, R2_epsilon = metricas(
            epsilon_vals,
            epsilon_pred
        )
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        #            Crear y guardar figuras
        # ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──
        if graficar:
            GC_min = np.min(GC_vals)
            GC_max = np.max(GC_vals)
            GC_fino = np.linspace(GC_min, GC_max, 500)
            s_fino = (GC_fino**k)/(GC_fino**k + C_semimax**k)
            X_fino = np.column_stack([
                s_fino**j for j in range(1, grado + 1)
            ])

            a_fino = a0 + X_fino @ coef_a
            b_fino = b0 + X_fino @ coef_b
            epsilon_fino = epsilon0 + X_fino @ coef_epsilon

            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            #                 Ajuste de a(C)
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            plt.figure(figsize=(8, 5))
            plt.plot(
                GC_vals,
                a_vals,
                "o",
                label=r"Datos $a(\mathrm{C})$"
            )
            plt.plot(
                GC_fino,
                a_fino,
                "-",
                linewidth=2,
                label=rf"Ajuste en $s$, grado {grado}"
            )
            plt.xlabel(r"$\mathrm{C}\ [\mu\mathrm{M}]$")
            plt.ylabel(r"$a$")
            plt.title(r"Ajuste explícito de $a(\mathrm{C})$")
            plt.grid(alpha=0.3)
            plt.legend(frameon=True, fancybox=False, edgecolor="black", loc="right")
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            if guardar:
                nombre_archivo_1=f"HHtoFHNBarrett_coeficienteFHNB_aC_ajuste_s.pdf"
                if ruta is None:
                    ruta_completa = Path(nombre_archivo_1)
                else:
                    ruta_completa = Path(ruta) / nombre_archivo_1
                ruta_completa.parent.mkdir(parents=True,exist_ok=True)
                plt.savefig(ruta_completa, bbox_inches="tight", format="pdf")
            plt.show()

            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            #                 Ajuste de b(C)
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            plt.figure(figsize=(8, 5))
            plt.plot(
                GC_vals,
                b_vals,
                "o",
                label=r"Datos $b(\mathrm{C})$"
            )
            plt.plot(
                GC_fino,
                b_fino,
                "-",
                linewidth=2,
                label=rf"Ajuste en $s$, grado {grado}"
            )
            plt.xlabel(r"$\mathrm{C}\ [\mu\mathrm{M}]$")
            plt.ylabel(r"$b$")
            plt.title(r"Ajuste explícito de $b(\mathrm{C})$")
            plt.grid(alpha=0.3)
            plt.legend(frameon=True, fancybox=False, edgecolor="black", loc="right")
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            if guardar:
                nombre_archivo_2=f"HHtoFHNBarrett_coeficienteFHNB_bC_ajuste_s.pdf"
                if ruta is None:
                    ruta_completa = Path(nombre_archivo_2)
                else:
                    ruta_completa = Path(ruta) / nombre_archivo_2
                ruta_completa.parent.mkdir(parents=True,exist_ok=True)
                plt.savefig(ruta_completa, bbox_inches="tight", format="pdf")
            plt.show()

            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            #                 Ajuste de eps(C)
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            plt.figure(figsize=(8, 5))
            plt.plot(
                GC_vals,
                epsilon_vals,
                "o",
                label=r"Datos $\varepsilon(\mathrm{C})$"
            )
            plt.plot(
                GC_fino,
                epsilon_fino,
                "-",
                linewidth=2,
                label=rf"Ajuste en $s$, grado {grado}"
            )
            plt.xlabel(r"$\mathrm{C}\ [\mu\mathrm{M}]$")
            plt.ylabel(r"$\varepsilon$")
            plt.title(r"Ajuste explícito de $\varepsilon(\mathrm{C})$")
            plt.grid(alpha=0.3)
            plt.legend(frameon=True, fancybox=False, edgecolor="black", loc="right")
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            if guardar:
                nombre_archivo_3=f"HHtoFHNBarrett_coeficienteFHNB_epsC_ajuste_s.pdf"
                if ruta is None:
                    ruta_completa = Path(nombre_archivo_3)
                else:
                    ruta_completa = Path(ruta) / nombre_archivo_3
                ruta_completa.parent.mkdir(parents=True,exist_ok=True)
                plt.savefig(ruta_completa, bbox_inches="tight", format="pdf")
            plt.show()

            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            #                 Gráfico de errores
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            plt.figure(figsize=(8, 4))
            plt.plot(
                GC_vals,
                res_a,
                "o-",
                label=r"Residuo de $a$"
            )
            plt.plot(
                GC_vals,
                res_b,
                "s-",
                label=r"Residuo de $b$"
            )
            plt.plot(
                GC_vals,
                res_epsilon,
                "^-",
                label=r"Residuo de $\varepsilon$"
            )
            plt.axhline(
                0,
                linestyle="--",
                linewidth=1
            )
            plt.xlabel(r"$\mathrm{C}\ [\mu\mathrm{M}]$")
            plt.ylabel(r"Residuo")
            plt.title(r"Residuos del ajuste de parámetros reducidos")
            plt.grid(alpha=0.3)
            plt.legend(frameon=True, fancybox=False, edgecolor="black", loc="lower right")
            # ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
            if guardar:
                nombre_archivo_4=f"HHtoFHNBarrett_coeficienteFHNB_errores_ajuste_s.pdf"
                if ruta is None:
                    ruta_completa = Path(nombre_archivo_4)
                else:
                    ruta_completa = Path(ruta) / nombre_archivo_4
                ruta_completa.parent.mkdir(parents=True,exist_ok=True)
                plt.savefig(ruta_completa, bbox_inches="tight", format="pdf")
            plt.show()

        resultado = {
            "grado": grado,
            "k": k,
            "C_semimax": C_semimax,
            "GC_vals": GC_vals,
            "s_vals": s_vals,

            "a0": a0,
            "b0": b0,
            "epsilon0": epsilon0,

            "a_vals": a_vals,
            "b_vals": b_vals,
            "epsilon_vals": epsilon_vals,

            "coef_a": coef_a,
            "coef_b": coef_b,
            "coef_epsilon": coef_epsilon,

            "a_pred": a_pred,
            "b_pred": b_pred,
            "epsilon_pred": epsilon_pred,

            "res_a": res_a,
            "res_b": res_b,
            "res_epsilon": res_epsilon,

            "RMSE_a": RMSE_a,
            "RMSE_b": RMSE_b,
            "RMSE_epsilon": RMSE_epsilon,

            "error_max_a": error_max_a,
            "error_max_b": error_max_b,
            "error_max_epsilon": error_max_epsilon,

            "R2_a": R2_a,
            "R2_b": R2_b,
            "R2_epsilon": R2_epsilon
        }

        self.resultado_ajuste_parametros_FHN_Barrett_s = resultado

        return resultado

    # ────────────────────────────────────────────────────────────────────────
    # Evaluar los valores a([GC]). b([GC]) y varepsilon([GC])
    # ────────────────────────────────────────────────────────────────────────
    def evaluar_parametros_FHN_Barrett(
        self,
        GC,
        resultado_ajuste=None
    ):
        """
        Evalúa a([GC]), b([GC]) y epsilon([GC]) usando el ajuste polinómico
        en s([GC]).

        Si resultado_ajuste=None, usa
        self.resultado_ajuste_parametros_FHN_Barrett_s.
        """

        if resultado_ajuste is None:

            if not hasattr(self, "resultado_ajuste_parametros_FHN_Barrett_s"):
                raise ValueError(
                    "Primero debes ejecutar ajustar_parametros_FHN_Barrett_en_s()."
                )

            resultado_ajuste = self.resultado_ajuste_parametros_FHN_Barrett_s

        grado = resultado_ajuste["grado"]
        k = resultado_ajuste["k"]
        C_semimax = resultado_ajuste["C_semimax"]

        a0 = resultado_ajuste["a0"]
        b0 = resultado_ajuste["b0"]
        epsilon0 = resultado_ajuste["epsilon0"]

        coef_a = resultado_ajuste["coef_a"]
        coef_b = resultado_ajuste["coef_b"]
        coef_epsilon = resultado_ajuste["coef_epsilon"]

        GC = np.asarray(GC, dtype=float)

        s = (GC**k)/(GC**k + C_semimax**k)

        a = a0
        b = b0
        epsilon = epsilon0

        for j in range(1, grado + 1):
            a = a + coef_a[j-1]*s**j
            b = b + coef_b[j-1]*s**j
            epsilon = epsilon + coef_epsilon[j-1]*s**j

        return a, b, epsilon