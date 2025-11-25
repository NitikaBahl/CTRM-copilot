# 🇮🇳 CTRM Mini Copilot  
### Commodity Forecasting • Risk Analytics • INR Conversion • GARCH Volatility • PDF Reports • LLM-Powered Insights

A full-stack **CTRM (Commodity Trading & Risk Management) analytics dashboard**, built with:

✨ Machine Learning Forecasting  
✨ Financial Risk Modelling  
✨ Streamlit UI  
✨ GARCH Volatility  
✨ INR Price Conversion  
✨ PDF Report Generation  
✨ LLM-based Copilot Summaries  

This project is designed for **trading, risk analytics, forecasting, and portfolio monitoring** — all in one clean interface.  
Built as a portfolio project for AI/ML roles such as at **Robosoft Solutions (AI & ML Coders with CTRM Expertise)**.

---

## 🚀 Features

### 🔮 **1. ML-Based Commodity Forecasts (Random Forest + Exponential Smoothing)**
- 3–21 day forecast horizon  
- Daily & Weekly intervals supported  
- Dual-Model Forecast (RF + ES)  
- Forecasts automatically converted to INR  

### 📈 **2. Risk Analytics**
- Historical Value at Risk (VaR 95%)  
- 30-day Annualized Volatility  
- Max Drawdown  
- Exposure Analysis  
- **GARCH Volatility** (if `arch` installed)

### 💱 **3. INR Conversion (USD → INR)**
- Live FX rate pulled from Yahoo Finance (`USDINR=X`)
- All charts, metrics, and forecasts displayed in ₹ INR  

### 🤖 **4. AI Copilot (LLM-Powered)**
Ask questions like:  
> *“What is today’s VaR?”*  
> *“Summarize the risk profile of Gold.”*  
> *“Forecast movement for the next week.”*

The Copilot responds with **concise, actionable insights**.

### 🧾 **5. PDF Report Generator**
- Single-click “Download Daily Report”
- Includes chart, metrics, exposure, AI summary  
- Auto-formatted PDF via FPDF  
- Professional look for presentations or trading logs

### 📊 **6. Interactive Charts**
- Close price chart (INR)  
- Forecast overlay  
- Plotly-based zooming, panning, and exporting  

---

## 🛠 Tech Stack

- **Python 3.11**  
- **Streamlit** — dashboard  
- **yfinance** — market data + FX  
- **scikit-learn** — Random Forest forecasting  
- **statsmodels** — Exponential Smoothing  
- **arch** — GARCH (optional)  
- **FPDF** — PDF report generator  
- **Plotly** — charts  
- **Pandas / NumPy** — data handling  
- **OpenAI** (optional) — LLM Copilot  

---

## 📁 Project Structure

```bash
ctrm-copilot/
│── app.py
│── requirements.txt
│── README.md
│── data/
│   └── data.py
│── models/
│   ├── models.py
│   └── garch_model.py
│── risk/
│   └── risk.py
│── utils/
│   └── pdf_report.py
│── llm/
│   └── llm_agent.py

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Active-success)
![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)
![Platform](https://img.shields.io/badge/Platform-macOS%20%7C%20Windows%20%7C%20Linux-lightgrey)
![Stars](https://img.shields.io/github/stars/<your-username>/ctrm-mini-copilot?style=social)
![Forks](https://img.shields.io/github/forks/<your-username>/ctrm-mini-copilot?style=social)
