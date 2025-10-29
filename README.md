# HuggingFace-Final-Project-Agent
An individual repository containing files related to the Final Test for the HuggingFace Unit 4 Certification exam as an isolated project, given the HF Space 404 error that doesn't enable the agent to retrieve the GAIA questions and solve them

![status](https://img.shields.io/badge/status-experimental-orange)
![course](https://img.shields.io/badge/HF%20AI%20Agents-Unit%204%20Final-blue)
![gaia](https://img.shields.io/badge/target-GAIA%20Level%201-purple)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![requires](https://img.shields.io/badge/requirements-smolagents-informational)
![ffmpeg](https://img.shields.io/badge/depends-FFmpeg-critical)
![api\_down](https://img.shields.io/badge/mode-manual%20questions%20\(API%20down\)-red)

This repository contains an **isolated testing environment** for a HuggingFace **smolagents**-based agent originally built to solve the **GAIA Level-1 questions** as part of the **Unit 4 final test of the HuggingFace AI Agents course**.

Because the **official GAIA scoring API is currently unavailable**, this repo demonstrates the agent using **manually supplied GAIA-style questions** instead of live ones.

---

## 📦 Installation

```bash
pip install -r requirements.txt
```

---

## 🎧 FFmpeg

**Required for audio & YouTube tools.**

**Debian / Ubuntu**

```bash
sudo apt update && sudo apt install ffmpeg
```

**macOS (Homebrew)**

```bash
brew install ffmpeg
```

**Windows (Chocolatey)**

```bash
choco install ffmpeg
```

---

## 🧠 Purpose

* Emulates GAIA L1 evaluation flow locally
* Uses the HF Unit-4 tool stack (speech, Wikipedia, search, spreadsheets, chess, YouTube…)
* Works with **manual GAIA-style questions** while the API is down

---

## ⚠️ Status

* ❌ Not connected to the official HF scoring backend
* ✅ Mirrors the intended solving flow
* ✅ Offline and self-contained

---

