import streamlit as st
import numpy as np
import plotly.graph_objects as go
import pandas as pd

# --- CLASE DEL SISTEMA DINÁMICO ---
class PowerSystemSim:
    def __init__(self, H, D, Tw, R, Kp, Ki, T_servo):
        self.H, self.D, self.Tw, self.R = H, D, Tw, R
        self.Kp, self.Ki, self.T_servo = Kp, Ki, T_servo
        self.speed, self.gate_pos, self.Pm, self.integral_gov, self.Pm_state = 1.0, 0.5, 0.5, 0.0, 0.5

    def step(self, Pe, dt):
        # 1. GOBERNADOR CON ESTATISMO
        error_speed = (1.0 - self.speed) - (self.R * (self.gate_pos - 0.5))
        self.integral_gov += error_speed * dt
        u = (self.Kp * error_speed) + (self.Ki * self.integral_gov)
        
        # 2. SERVOMOTOR (Actuador de Válvula)
        self.gate_pos += ((u + 0.5 - self.gate_pos) / self.T_servo) * dt
        self.gate_pos = np.clip(self.gate_pos, 0, 1.0)
        
        # 3. TURBINA FRANCIS (Efecto Tw y Fase no Mínima)
        dPm_state = (self.gate_pos - self.Pm_state) / (0.5 * self.Tw)
        self.Pm_state += dPm_state * dt
        self.Pm = self.gate_pos - (self.Tw * dPm_state)
        
        # Riesgo de Cavitación (Transitorio de presión)
        risk = abs(self.Tw * dPm_state)
        
        # 4. GENERADOR (Ecuación de Oscilación con H)
        d_speed = (self.Pm - Pe - self.D * (self.speed - 1.0)) / (2 * self.H)
        self.speed += d_speed * dt
        
        return self.speed, self.Pm, self.gate_pos, risk

# --- FUNCIÓN DE SIMULACIÓN POR LOTES ---
def run_simulation(H, Tw, Kp, Ki, load_change):
    sim = PowerSystemSim(H, 1.0, Tw, 0.05, Kp, Ki, 0.2)
    dt, total_time = 0.02, 40
    time = np.arange(0, total_time, dt)
    results = []
    for t in time:
        pe = 0.5 + load_change if t > 5.0 else 0.5
        s, pm, g, r = sim.step(pe, dt)
        results.append([t, s*60, pm, pe, g, r])
    return pd.DataFrame(results, columns=['T', 'Hz', 'Pm', 'Pe', 'Gate', 'Risk'])

# --- INTERFAZ DE USUARIO (GUI) ---
st.set_page_config(page_title="Francis Power Sim Pro", layout="wide")
st.title("🌊 Simulador Maestro: Generación Hidráulica & Control")
st.markdown("Simulación de Generador de **12 MVA** con Turbina Francis y Análisis de Estabilidad.")

# Sidebar - Parámetros
with st.sidebar:
    st.header("⚙️ Parámetros del Sistema")
    h_val = st.number_input("Inercia (H) [s]", 0.5, 15.0, 2.036, help="Calculado previamente para J=5500 kg-m2")
    tw_val = st.slider("Tiempo del Agua (Tw) [s]", 0.5, 4.0, 1.5)
    
    st.header("🎮 Control Manual")
    kp_m = st.slider("Kp Manual", 0.1, 8.0, 2.5)
    ki_m = st.slider("Ki Manual", 0.0, 2.0, 0.5)
    
    st.header("⚡ Escenario de Red")
    load_delta = st.slider("Salto de Carga (ΔPe)", -0.4, 0.5, 0.2)
    alert_thresh = st.slider("Umbral de Alarma Cavitación", 0.05, 0.4, 0.15)

# --- LÓGICA DE AUTOTUNING ---
kp_auto = round(h_val / (1.2 * tw_val), 2)
ki_auto = round(kp_auto / (3.0 * tw_val), 2)

# --- CÁLCULOS ---
df_manual = run_simulation(h_val, tw_val, kp_m, ki_m, load_delta)
df_auto = run_simulation(h_val, tw_val, kp_auto, ki_auto, load_delta)

# --- ALARMA VISUAL ---
max_risk_m = df_manual['Risk'].max()
if max_risk_m > alert_thresh:
    st.error(f"🚨 ALERTA CRÍTICA: Cavitación en Control Manual detectada ({max_risk_m:.3f}).")
else:
    st.success(f"✅ Estabilidad Mecánica: Control Manual dentro de límites.")

# --- VISUALIZACIÓN GRÁFICA ---
col1, col2 = st.columns(2)

with col1:
    fig_f = go.Figure()
    fig_f.add_trace(go.Scatter(x=df_manual['T'], y=df_manual['Hz'], name="Manual (Agresivo)", line=dict(color='red')))
    fig_f.add_trace(go.Scatter(x=df_auto['T'], y=df_auto['Hz'], name="Autotuning (Seguro)", line=dict(color='#00f2ff')))
    fig_f.update_layout(title="Respuesta de Frecuencia (Nadir)", yaxis_title="Hz", template="plotly_dark")
    st.plotly_chart(fig_f, use_container_width=True)

with col2:
    fig_r = go.Figure()
    fig_r.add_trace(go.Scatter(x=df_manual['T'], y=df_manual['Risk'], name="Riesgo Manual", fill='tozeroy', line=dict(color='red', width=1)))
    fig_r.add_trace(go.Scatter(x=df_auto['T'], y=df_auto['Risk'], name="Riesgo Auto", fill='tonexty', line=dict(color='#00f2ff', width=1)))
    fig_r.add_hline(y=alert_thresh, line_dash="dash", line_color="yellow", annotation_text="Límite Alarma")
    fig_r.update_layout(title="Riesgo de Cavitación (Transitorio de Presión)", template="plotly_dark")
    st.plotly_chart(fig_r, use_container_width=True)

# --- MÉTRICAS Y EXPORTACIÓN ---
st.divider()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Hz Mínimo (Manual)", f"{df_manual['Hz'].min():.2f} Hz")
c2.metric("Hz Mínimo (Auto)", f"{df_auto['Hz'].min():.2f} Hz")
c3.metric("Kp Recomendado", kp_auto)
c4.metric("Ki Recomendado", ki_auto)

st.download_button(
    label="📥 Descargar Reporte de Ingeniería (CSV)",
    data=df_manual.to_csv(index=False).encode('utf-8'),
    file_name='simulacion_francis_manual.csv',
    mime='text/csv'
)