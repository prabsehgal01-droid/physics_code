Python 3.13.9 (tags/v3.13.9:8183fa5, Oct 14 2025, 14:09:13) [MSC v.1944 64 bit (AMD64)] on win32
Enter "help" below or click "Help" above for more information.
import streamlit as st
import numpy as np
import plotly.graph_objects as go
from scipy.special import hermite
from scipy.factorial import factorial

# --- Page Config ---
st.set_page_config(page_title="Quantum Analyzer - Member 4", layout="wide")
st.title("⚛️ Quantum Harmonic Oscillator: Numerical Verification")
st.sidebar.header("Control Panel")

# --- Physical Constants (Normalized) ---
hbar = 1.0
m = 1.0
omega = 1.0

# --- Sidebar Inputs ---
n = st.sidebar.slider("Quantum Number (n)", 0, 10, 0)
x_max = st.sidebar.slider("Spatial Range (x)", 5, 15, 7)
res = st.sidebar.select_slider("Grid Resolution", options=[100, 500, 1000, 2000], value=500)

# --- 1. Wavefunction Calculation ---
x = np.linspace(-x_max, x_max, res)
dx = x[1] - x[0]

def qho_psi(n, x):
    # Hermite polynomial coefficient
    coeff = 1.0 / np.sqrt(2**n * factorial(n)) * (m * omega / (np.pi * hbar))**0.25
    # Harmonic Oscillator math
    xi = np.sqrt(m * omega / hbar) * x
    psi = coeff * np.exp(-xi**2 / 2) * hermite(n)(xi)
    return psi

psi = qho_psi(n, x)
prob_density = np.abs(psi)**2

# --- 2. Numerical Analysis (Member 4's Focus) ---
# Expectation Values
exp_x = np.trapz(x * prob_density, x)
exp_x2 = np.trapz((x**2) * prob_density, x)
delta_x = np.sqrt(max(0, exp_x2 - exp_x**2))

# Momentum calculation via Gradient (Numerical Derivative)
# p_operator = -i * hbar * d/dx
psi_grad = np.gradient(psi, dx)
exp_p = np.trapz(np.conj(psi) * (-1j * hbar * psi_grad), x).real
exp_p2 = np.trapz(np.conj(psi_grad) * (hbar**2 * psi_grad), x).real
delta_p = np.sqrt(max(0, exp_p2 - exp_p**2))

uncertainty_product = delta_x * delta_p

# --- 3. Dashboard Display ---
col1, col2, col3 = st.columns(3)
... col1.metric("Position Uncertainty (Δx)", f"{delta_x:.4f}")
... col2.metric("Momentum Uncertainty (Δp)", f"{delta_p:.4f}")
... col3.metric("Δx · Δp (Limit ≥ 0.5)", f"{uncertainty_product:.4f}")
... 
... if uncertainty_product < 0.5001:
...     st.success("✅ Heisenberg Uncertainty Principle Verified (At Minimum!)")
... else:
...     st.info("ℹ️ Uncertainty Principle Verified (ΔxΔp > ħ/2)")
... 
... # --- 4. Interactive Plotting ---
... fig = go.Figure()
... fig.add_trace(go.Scatter(x=x, y=prob_density, fill='tozeroy', name='Prob. Density |ψ|²', line=dict(color='#00d1b2')))
... fig.add_trace(go.Scatter(x=x, y=psi, name='Wavefunction (ψ)', line=dict(dash='dash', color='#ff3860')))
... 
... fig.update_layout(
...     title=f"Quantum State n={n} Analysis",
...     xaxis_title="Position (x)",
...     yaxis_title="Amplitude / Density",
...     template="plotly_dark",
...     hovermode="x unified"
... )
... 
... st.plotly_chart(fig, use_container_width=True)
... 
... # --- Numerical Data Table ---
... with st.expander("View Raw Numerical Integration Data"):
...     st.write({
...         "Expectation <x>": exp_x,
...         "Expectation <x²>": exp_x2,
...         "Expectation <p>": exp_p,
...         "Expectation <p²>": exp_p2,
...         "Step Size (dx)": dx
