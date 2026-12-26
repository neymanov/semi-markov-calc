import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Yarımmarkov Kalkulyatoru", layout="wide")

st.title("İki və Qarışıq Ekranlı Yarımmarkov Prosesləri Kalkulyatoru")
st.markdown(
    "Dissertasiyanın **I Fəsli** üzrə analitik düsturların hesablanması, qrafiklərin qurulması və **Monte-Karlo** simulyasiyası ilə yoxlanılması."
)

# --- Yardımçı funksiya: Asimmetrik Laplas sıçrayışları ---
def sample_asymmetric_laplace(p, alpha, beta, size=1):
    u = np.random.rand(size)
    pos = np.random.exponential(scale=1.0 / alpha, size=size)
    neg = -np.random.exponential(scale=1.0 / beta, size=size)
    return np.where(u < p, pos, neg)

# --- Bölmə seçimi ---
tab1, tab2, tab3 = st.tabs([
    "1.1. İki əks etdirən ekran",
    "1.2. Əks etdirən və udan ekran",
    "1.3. Əks etdirən və gecikdirən ekran"
])

# ==============================================================================
# 1.1. İKİ ƏKS ETDİRƏN EKRANLI PROSES
# ==============================================================================
with tab1:
    st.header("1.1. İki əks etdirən ekran (0 və a)")
    col_in, col_out = st.columns([1, 2])

    with col_in:
        a1 = st.number_input("Yuxarı sərhəd (a)", value=10.0, min_value=0.5, step=0.5, key="a1")
        alpha1 = st.number_input("Müsbət sıçrayış parametri (α)", value=1.0, min_value=0.1, step=0.1, key="al1")
        beta1 = st.number_input("Mənfi sıçrayış parametri (β)", value=1.5, min_value=0.1, step=0.1, key="be1")
        p1 = st.slider("Müsbət sıçrayış ehtimalı (p)", 0.05, 0.95, 0.40, 0.05, key="p1")
        q1 = 1.0 - p1
        st.caption(f"Mənfi sıçrayış ehtimalı: q = {q1:.2f}")
        run_mc1 = st.checkbox("Monte-Karlo yoxlamasını işə sal (1.1)", value=False)
        steps1 = st.number_input("Simulyasiya addımları", value=200000, min_value=10000, step=50000, key="st1")

    gamma1 = beta1 * p1 - alpha1 * q1
    mean_eta1 = p1 / alpha1 - q1 / beta1
    xs1 = np.linspace(0, a1, 300)

    if abs(gamma1) < 1e-9:
        # Simmetrik hal
        denom = 1/alpha1 + 1/beta1 + a1
        pi_vals = (1/alpha1 + xs1) / denom
        p0_1 = (1/alpha1) / denom
        pa_1 = (1/beta1) / denom
        ex_1 = (a1 * (1/beta1 + a1/2)) / denom
        rejim = "Simmetrik (γ = 0)"
    else:
        ratio = (p1 * beta1) / (q1 * alpha1)
        denom = 1.0 - ratio * np.exp(gamma1 * a1)
        pi_vals = (1.0 - ratio * np.exp(gamma1 * xs1)) / denom
        p0_1 = (1.0 - ratio) / denom
        pa_1 = 1.0 - (1.0 - ratio * np.exp(gamma1 * a1)) / denom
        # Stasionar orta qiymət (ədədi inteqrallama)
        ex_1 = np.trapezoid(1.0 - pi_vals, xs1) + a1 * pa_1
        rejim = f"Asimmetrik (γ = {gamma1:.4f})"

    with col_out:
        st.info(f"**Rejim:** {rejim} | **Orta sıçrayış E[η₁]:** {mean_eta1:.4f}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Aşağı ekran P{X(∞)=0}", f"{p0_1*100:.2f}%")
        m2.metric("Yuxarı ekran P{X(∞)=a}", f"{pa_1*100:.2f}%")
        m3.metric("Orta qiymət E[X(∞)]", f"{ex_1:.2f}")

        if run_mc1:
            with st.spinner("Monte-Karlo simulyasiyası hesablanır..."):
                X = a1 / 2.0
                etas = sample_asymmetric_laplace(p1, alpha1, beta1, int(steps1))
                burn_in = int(steps1 * 0.05)
                c0, ca, sx, cnt = 0, 0, 0.0, 0
                for k in range(int(steps1)):
                    if k >= burn_in:
                        cnt += 1
                        sx += X
                        if X == 0.0: c0 += 1
                        elif X == a1: ca += 1
                    X = min(a1, max(0.0, X + etas[k]))
                st.success(
                    f"**Monte-Karlo Nəticəsi:** P0 = {c0/cnt*100:.2f}% | "
                    f"Pa = {ca/cnt*100:.2f}% | E[X] = {sx/cnt:.2f}"
                )

        fig1, ax1 = plt.subplots(figsize=(7, 3.5))
        ax1.plot(xs1, pi_vals, color="#1f77b4", linewidth=2, label="Π(x)")
        ax1.scatter([0, a1], [p0_1, 1 - pa_1], color="#1f77b4", zorder=5)
        ax1.set_title("Stasionar paylanma funksiyası Π(x)")
        ax1.set_xlabel("x")
        ax1.set_ylabel("Π(x)")
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        st.pyplot(fig1)

# ==============================================================================
# 1.2. YUXARIDA ƏKS ETDİRƏN, AŞAĞIDA UDAN EKRAN
# ==============================================================================
with tab2:
    st.header("1.2. Yuxarıda əks etdirən, aşağıda udan ekran (Orta udulma müddəti)")
    col_in2, col_out2 = st.columns([1, 2])

    with col_in2:
        a2 = st.number_input("Dividend həddi / yuxarı ekran (a)", value=10.0, min_value=1.0, step=1.0, key="a2")
        z2 = st.slider("Başlanğıc kapital (z)", 0.1, float(a2), min(4.0, float(a2)), 0.1, key="z2")
        m1_2 = st.number_input("Orta addım müddəti (m₁)", value=0.1, min_value=0.01, step=0.05, key="m1_2")
        alpha2 = st.number_input("α parametri", value=1.0, min_value=0.1, step=0.1, key="al2")
        beta2 = st.number_input("β parametri", value=1.0, min_value=0.1, step=0.1, key="be2")
        p2 = st.slider("p ehtimalı", 0.05, 0.95, 0.50, 0.05, key="p2")
        q2 = 1.0 - p2
        run_mc2 = st.checkbox("Monte-Karlo yoxlamasını işə sal (1.2)", value=False)
        trials2 = st.number_input("Sınaq sayı (R)", value=3000, min_value=500, step=500, key="tr2")

    gamma2 = beta2 * p2 - alpha2 * q2
    mean_eta2 = p2 / alpha2 - q2 / beta2
    zs2 = np.linspace(0.01, a2, 200)

    def calc_M(z_val):
        if abs(gamma2) < 1e-9:
            return m1_2 * alpha2 * beta2 * ((a2 + 1/beta2)*z_val - (z_val**2)/2 + a2/alpha2 + 1/(alpha2*beta2))
        else:
            term = np.exp(gamma2 * a2) - np.exp(gamma2 * (a2 - z_val))
            return (m1_2 / mean_eta2) * ((beta2 / (gamma2**2)) * term - z_val) + (m1_2 / (alpha2 * mean_eta2)) * term

    mz_val = calc_M(z2)
    mz_curve = [calc_M(v) for v in zs2]

    with col_out2:
        st.metric(f"Orta udulma (yaşama) müddəti M({z2:.1f})", f"{mz_val:.2f}")

        if run_mc2:
            with st.spinner("Monte-Karlo simulyasiyası hesablanır..."):
                X = np.full(int(trials2), float(z2))
                t = np.zeros(int(trials2))
                active = X > 0.0
                while np.any(active):
                    n_act = np.sum(active)
                    t[active] += np.random.exponential(scale=m1_2, size=n_act)
                    etas = sample_asymmetric_laplace(p2, alpha2, beta2, size=n_act)
                    X_new = X[active] + etas
                    X[active] = np.where(X_new <= 0.0, 0.0, np.minimum(a2, X_new))
                    active = X > 0.0
                st.success(f"**Monte-Karlo Nəticəsi:** M({z2:.1f}) = {np.mean(t):.2f}")

        fig2, ax2 = plt.subplots(figsize=(7, 3.5))
        ax2.plot(zs2, mz_curve, color="#d62728", linewidth=2, label=f"a = {a2}")
        ax2.scatter([z2], [mz_val], color="black", zorder=5, label=f"z = {z2}")
        ax2.set_title("Başlanğıc vəziyyətdən asılı orta udulma müddəti M(z)")
        ax2.set_xlabel("Başlanğıc vəziyyət z")
        ax2.set_ylabel("M(z)")
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        st.pyplot(fig2)

# ==============================================================================
# 1.3. YUXARIDA ƏKS ETDİRƏN, AŞAĞIDA GECİKDİRƏN EKRAN
# ==============================================================================
with tab3:
    st.header("1.3. Yuxarıda əks etdirən, aşağıda gecikdirən ekran")
    col_in3, col_out3 = st.columns([1, 2])

    with col_in3:
        a3 = st.number_input("Anbar tutumu (a)", value=10.0, min_value=0.5, step=0.5, key="a3")
        m1_3 = st.number_input("Sifarişlər arası orta müddət (m₁)", value=2.0, min_value=0.1, step=0.5, key="m1_3")
        d1_3 = st.number_input("Gecikmə müddəti (d₁)", value=4.0, min_value=0.0, step=0.5, key="d1_3")
        alpha3 = st.number_input("α parametri", value=1.0, min_value=0.1, step=0.1, key="al3")
        beta3 = st.number_input("β parametri", value=1.5, min_value=0.1, step=0.1, key="be3")
        p3 = st.slider("p ehtimalı", 0.05, 0.95, 0.40, 0.05, key="p3")
        q3 = 1.0 - p3

    theta3 = d1_3 / m1_3
    gamma3 = beta3 * p3 - alpha3 * q3

    def calc_p0_pa_delay(th):
        if abs(gamma3) < 1e-9:
            denom = 1 + th * q3 + alpha3 / beta3 + alpha3 * a3
            p0 = (1 + th * q3) / denom
            pa = (alpha3 / beta3) / denom
        else:
            ratio = (p3 * beta3) / (q3 * alpha3)
            denom = 1 + th * q3 - ratio * np.exp(gamma3 * a3)
            p0 = (1 + th * q3 - ratio) / denom
            pa = 1.0 - (1 + th * q3 - ratio * np.exp(gamma3 * a3)) / denom
        return p0 * 100, pa * 100

    p0_3, pa_3 = calc_p0_pa_delay(theta3)

    with col_out3:
        st.info(f"**Gecikmə əmsalı θ = d₁ / m₁:** {theta3:.2f}")
        k1, k2, k3 = st.columns(3)
        k1.metric("Boş qalma Π(0)", f"{p0_3:.2f}%")
        k2.metric("Tam dolma P{X(∞)=a}", f"{pa_3:.2f}%")
        k3.metric("Aralıq ehtimal", f"{100 - p0_3 - pa_3:.2f}%")

        thetas = np.linspace(0, max(6.0, theta3 + 1.0), 100)
        p0_list, pa_list = zip(*[calc_p0_pa_delay(th) for th in thetas])

        fig3, ax3 = plt.subplots(figsize=(7, 3.5))
        ax3.plot(thetas, p0_list, color="#d62728", linewidth=2, label="Aşağı gecikdirən ekran Π(0) (%)")
        ax3.plot(thetas, pa_list, color="#2ca02c", linestyle="--", linewidth=2, label="Yuxarı əks etdirən ekran (%)")
        ax3.axvline(theta3, color="gray", linestyle=":", label=f"Cari θ = {theta3:.2f}")
        ax3.set_title("Gecikmə əmsalının (θ) ekran ehtimallarına təsiri")
        ax3.set_xlabel("θ = d₁ / m₁")
        ax3.set_ylabel("Ehtimal (%)")
        ax3.grid(True, alpha=0.3)
        ax3.legend()
        st.pyplot(fig3)
