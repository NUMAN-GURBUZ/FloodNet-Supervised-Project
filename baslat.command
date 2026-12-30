#!/bin/bash
# FloodNet arayuzunu baslatir (kapatmak icin Ctrl + C)
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "Sanal ortam bulunamadi. Once kurulum.command dosyasini calistirin."
  exit 1
fi
exec .venv/bin/python -m streamlit run app.py
